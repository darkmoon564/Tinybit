"""1,000-step FineWeb-Edu QAT + 3B Teacher Distillation for LittleBit-2 (0.5 BPW),
optimized for Kaggle T4 x2 (student on cuda:0, frozen 4-bit teacher on cuda:1).

Includes:
  - Streaming HuggingFaceFW/fineweb-edu (sample-10BT) -> zero giant dataset download
  - Uniform 0.5 BPW LittleBit-2 (Dual-SVID + Joint-ITQ) for apples-to-apples comparison
    against the 200-step WikiText-2 checkpoint
  - Compact FP16 embedding export (~281 MB total instead of 541 MB)
  - Automatic post-training eval on 64 WT2 chunks (16,384 tokens) + 4 greedy generations
  - Automatic autonomous weight-space diagnosis & surgical validation (k8 + top auto-discovered spike)
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, Iterator, List, Tuple

import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tinybit import (
    DistillationConfig,
    LittleBitLinear,
    QATDistillationTrainer,
    convert_model_to_littlebit,
    model_memory_report,
    pack_model,
    profile_activations,
    repetition_score,
)
from tinybit.hessian_repair import convert_model_hessian_littlebit2

STUDENT_ID = "Qwen/Qwen2.5-0.5B"
TEACHER_ID = "Qwen/Qwen2.5-3B"
ITQ_ITERS = 30
SEQ_LEN = 256


def parse_args():
    p = argparse.ArgumentParser(description="FineWeb-Edu QAT + Teacher Distillation for LittleBit-2")
    p.add_argument("--bpw", type=float, default=1.0, help="Target bits per weight (e.g., 1.0, 0.75, 0.5)")
    p.add_argument("--steps", type=int, default=1000, help="Number of QAT optimizer steps")
    p.add_argument("--lr-latent", type=float, default=2e-4, help="Learning rate for latent shadow weights")
    p.add_argument("--lr-scale", type=float, default=1e-3, help="Learning rate for FP16 scales (h, g, l)")
    p.add_argument("--hessian", action="store_true", help="Use Hessian-LittleBit-2 + ARB-X initialization before QAT")
    p.add_argument("--cal-chunks", type=int, default=32, help="Calibration chunks for Hessian whitening")
    p.add_argument("--arb-iters", type=int, default=5, help="ARB-X alternating refinement iterations")
    return p.parse_args()


def fineweb_batch_stream(
    tokenizer,
    seq_len: int = 256,
    batch_size: int = 2,
) -> Iterator[Dict[str, torch.Tensor]]:
    """Stream FineWeb-Edu (sample-10BT) and pack into clean fixed-length token batches."""
    ds = load_dataset(
        "HuggingFaceFW/fineweb-edu",
        name="sample-10BT",
        split="train",
        streaming=True,
    )
    buf: List[int] = []
    batch_chunks: List[torch.Tensor] = []

    for row in ds:
        text = row.get("text", "")
        if len(text) < 100:
            continue
        ids = tokenizer.encode(text, add_special_tokens=False)
        ids.append(tokenizer.eos_token_id)
        buf.extend(ids)

        while len(buf) >= seq_len:
            chunk = torch.tensor(buf[:seq_len], dtype=torch.long)
            buf = buf[seq_len:]
            batch_chunks.append(chunk)
            if len(batch_chunks) == batch_size:
                stacked = torch.stack(batch_chunks)
                batch_chunks = []
                yield {"input_ids": stacked, "labels": stacked}


@torch.no_grad()
def eval_chunks_tensor(model, chunks: torch.Tensor, device: torch.device, batch_size: int = 8) -> Dict:
    model.eval()
    items = []
    total_nll, total_tok, total_cor = 0.0, 0, 0
    for start in range(0, chunks.shape[0], batch_size):
        batch = chunks[start : start + batch_size].to(device)
        logits = model(input_ids=batch).logits.float()
        sl = logits[:, :-1, :].contiguous()
        sy = batch[:, 1:].contiguous()
        for b in range(batch.shape[0]):
            nll = F.cross_entropy(sl[b], sy[b], reduction="sum").item()
            nt = int(sy[b].numel())
            nc = int((sl[b].argmax(dim=-1) == sy[b]).sum().item())
            items.append({"nll_sum": nll, "n_tokens": nt, "ppl": math.exp(nll / nt)})
            total_nll += nll
            total_tok += nt
            total_cor += nc
    return {
        "ppl": math.exp(total_nll / total_tok),
        "top1_acc": total_cor / total_tok,
        "items": items,
    }


def build_disjoint_fineweb_64(tokenizer, skip_docs: int = 25000) -> torch.Tensor:
    ds = load_dataset(
        "HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True
    ).skip(skip_docs)
    buf, chunks = [], []
    for row in ds:
        text = row.get("text", "")
        if len(text) < 100:
            continue
        ids = tokenizer.encode(text, add_special_tokens=False) + [tokenizer.eos_token_id]
        buf.extend(ids)
        while len(buf) >= 256 and len(chunks) < 64:
            chunks.append(torch.tensor(buf[:256], dtype=torch.long))
            buf = buf[256:]
        if len(chunks) >= 64:
            break
    return torch.stack(chunks)


def build_wt2_64(tokenizer) -> torch.Tensor:
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    sep = tokenizer.encode("\n\n", add_special_tokens=False)
    buf, chunks = [], []
    for row in ds:
        if not row["text"].strip():
            continue
        buf.extend(tokenizer.encode(row["text"], add_special_tokens=False) + sep)
        while len(buf) >= 256 and len(chunks) < 64:
            chunks.append(torch.tensor(buf[:256], dtype=torch.long))
            buf = buf[256:]
        if len(chunks) >= 64:
            break
    return torch.stack(chunks)


def paired_bootstrap_ci(base_items, edit_items, n_boot=1000, seed=42):
    rng = random.Random(seed)
    n = len(base_items)
    deltas = []
    for _ in range(n_boot):
        idxs = [rng.randrange(n) for _ in range(n)]
        b_nll = sum(base_items[i]["nll_sum"] for i in idxs)
        e_nll = sum(edit_items[i]["nll_sum"] for i in idxs)
        toks = sum(base_items[i]["n_tokens"] for i in idxs)
        deltas.append(math.exp(e_nll / toks) - math.exp(b_nll / toks))
    deltas.sort()
    improved = sum(1 for b, e in zip(base_items, edit_items) if e["ppl"] < b["ppl"])
    return deltas[int(0.025 * n_boot)], deltas[int(0.975 * n_boot)], improved


def main():
    args = parse_args()
    target_bpw = args.bpw
    max_steps = args.steps
    tag = "hessian-lb2-arbx" if args.hessian else "littlebit2"
    save_path = Path(f"qwen2.5-0.5b-{tag}-{target_bpw}bpw-fineweb-{max_steps}steps.pt")
    report_path = Path(f"fineweb_{tag}_{target_bpw}bpw_{max_steps}steps_report.json")

    n_gpus = torch.cuda.device_count()
    student_dev = torch.device("cuda:0" if n_gpus >= 1 else "cpu")
    teacher_gpu = 1 if n_gpus >= 2 else 0
    # Only use bfloat16 on Ampere+ (compute capability >= 8.0); T4 (7.5) is ~3x faster in native float16!
    cc_major = torch.cuda.get_device_capability(0)[0] if n_gpus >= 1 else 0
    compute_dtype = torch.bfloat16 if cc_major >= 8 else torch.float16

    # With 2 GPUs (Kaggle T4 x2), student gets all 15 GB of cuda:0 -> batch_size=2!
    batch_size = 2 if n_gpus >= 2 else 1
    grad_accum = 8 if n_gpus >= 2 else 16

    print(
        f"GPUs detected: {n_gpus} (CC {cc_major}.x) | target_bpw={target_bpw} | "
        f"student={student_dev} | teacher=cuda:{teacher_gpu} | "
        f"dtype={compute_dtype} | bs={batch_size} x accum={grad_accum} | steps={max_steps}",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(STUDENT_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 1. Load & compress student with LittleBit-2 (or Hessian-LittleBit-2 + ARB-X)
    t0 = time.time()
    student = AutoModelForCausalLM.from_pretrained(STUDENT_ID, dtype=compute_dtype).to(student_dev)
    if args.hessian:
        cal_chunks = build_disjoint_fineweb_64(tokenizer, skip_docs=0)[: args.cal_chunks]
        rep = convert_model_hessian_littlebit2(
            student,
            cal_chunks=cal_chunks,
            target_bpw=target_bpw,
            use_itq=True,
            itq_iters=ITQ_ITERS,
            arb_iters=args.arb_iters,
            flip_u_signs=True,
            batch_size=4,
            verbose=True,
        )
        # Use smooth_beta=1.5 so +/-1 initialized shadow latents retain healthy SmoothSign gradients
        for mod in student.modules():
            if isinstance(mod, LittleBitLinear):
                mod.smooth_beta = 1.5
    else:
        rep = convert_model_to_littlebit(
            student, target_bpw=target_bpw, use_itq=True, itq_iters=ITQ_ITERS
        )
    print(rep.summary(), flush=True)
    print(f"Compression finished in {time.time() - t0:.1f}s\n", flush=True)

    # Keep master weights in FP32 + gradient checkpointing for rock-solid QAT
    student = student.float()
    student.gradient_checkpointing_enable()
    student.config.use_cache = False

    # 2. Load frozen Qwen2.5-3B teacher in native FP16 on cuda:1 (~6 GB of 15 GB -> 2x faster than 4-bit bnb!)
    teacher = AutoModelForCausalLM.from_pretrained(
        TEACHER_ID,
        dtype=compute_dtype,
        device_map={"": teacher_gpu},
    )
    teacher.eval()
    print(f"Loaded frozen {compute_dtype} teacher {TEACHER_ID} on cuda:{teacher_gpu}\n", flush=True)

    # 3. Run FineWeb-Edu QAT + Teacher Distillation
    # Use pure FP32 on T4 (CC < 8) to prevent FP16 activation overflow (max 65504) during QAT;
    # Ampere+ (CC >= 8) uses native bfloat16 safely.
    use_student_amp = cc_major >= 8
    t_train = time.time()
    trainer = QATDistillationTrainer(
        student=student,
        teacher=teacher,
        config=DistillationConfig(
            lr_latent=args.lr_latent,
            lr_scale=args.lr_scale,
            lr_other=5e-5,
            temperature=2.0,
            kl_alpha=0.7,
            grad_accum_steps=grad_accum,
            max_steps=max_steps,
            warmup_steps=50,
            log_every=50,
            use_amp=use_student_amp,
            amp_dtype=torch.bfloat16,
        ),
        device=student_dev,
    )
    history = trainer.train(fineweb_batch_stream(tokenizer, seq_len=SEQ_LEN, batch_size=batch_size))
    print(f"\nFinished {max_steps} QAT steps in {(time.time() - t_train) / 60:.1f} min", flush=True)

    # Free teacher before packing & eval
    del teacher, trainer
    gc.collect()
    torch.cuda.empty_cache()

    # 4. Pack to 1-bit uint8 + FP16 scales AND cast non-LittleBit params (embeddings) to FP16
    student.gradient_checkpointing_disable()
    student.config.use_cache = True
    n_packed = pack_model(student, scale_dtype=torch.float16)
    for mod in student.modules():
        if not isinstance(mod, LittleBitLinear):
            for p in mod.parameters(recurse=False):
                if p.is_floating_point():
                    p.data = p.data.half()

    mem = model_memory_report(student)
    torch.save(student.state_dict(), save_path)
    size_mb = os.path.getsize(save_path) / (1024**2)
    print(f"\nPacked {n_packed} linear projections -> {mem}", flush=True)
    print(f"Saved compact FP16-embed checkpoint: {save_path} ({size_mb:.2f} MB on disk)\n", flush=True)

    # 5. Evaluate on BOTH disjoint held-out FineWeb-Edu (in-domain) AND WikiText-2 (OOD)
    fw_chunks = build_disjoint_fineweb_64(tokenizer, skip_docs=25000)
    wt_chunks = build_wt2_64(tokenizer)
    base_fw = eval_chunks_tensor(student, fw_chunks, student_dev)
    base_wt2 = eval_chunks_tensor(student, wt_chunks, student_dev)
    print(
        f"=== {max_steps}-Step FineWeb-Edu {target_bpw}-BPW Baseline ===\n"
        f"  Disjoint FineWeb-Edu PPL (16K): {base_fw['ppl']:.2f} | Top-1: {100*base_fw['top1_acc']:.2f}%\n"
        f"  Held-out WikiText-2  PPL (16K): {base_wt2['ppl']:.2f} | Top-1: {100*base_wt2['top1_acc']:.2f}%\n",
        flush=True,
    )

    prompts = [
        "The capital of France is",
        "Question: What is 12 + 15?\nAnswer:",
        "In 1969, NASA landed humans on the",
        "def fibonacci(n):\n",
    ]
    print("=== Greedy Generations (32 tokens) ===", flush=True)
    gen_logs = []
    for p in prompts:
        ids = tokenizer(p, return_tensors="pt").input_ids.to(student_dev)
        out = student.generate(
            ids, max_new_tokens=32, do_sample=False, use_cache=True, pad_token_id=tokenizer.eos_token_id
        )
        new_toks = out[0, ids.shape[1] :].tolist()
        txt = tokenizer.decode(new_toks, skip_special_tokens=True)
        rep3 = repetition_score(new_toks, ngram=3)
        print(f"  PROMPT: {p!r}\n  OUTPUT: {txt!r} (rep3={rep3:.2f})\n", flush=True)
        gen_logs.append({"prompt": p, "output": txt, "rep3": rep3})

    # 6. Autonomous Weight-Space Profiling + Surgery Verification on BOTH In-Domain & OOD!
    sample_ids = tokenizer(prompts[0], return_tensors="pt").input_ids.to(student_dev)
    act_rows = profile_activations(student, sample_ids)
    k_acts = sorted(
        [a for a in act_rows if a["name"].endswith("self_attn.k_proj")],
        key=lambda x: x["max_abs"],
        reverse=True,
    )
    print(f"=== Top 5 k_proj Activation Spikes on {target_bpw}-BPW Checkpoint ===", flush=True)
    for a in k_acts[:5]:
        print(f"  {a['name']:36s} max_abs={a['max_abs']:8.2f} l2={a['l2_norm']:8.2f}", flush=True)

    k_layers = {
        idx: dict(student.named_modules())[f"model.layers.{idx}.self_attn.k_proj"]
        for idx in range(24)
    }
    orig_k_l = {idx: mod.l.data.clone() for idx, mod in k_layers.items()}

    surgery_results = []
    print("\n=== Quick Surgery Check (Disjoint FineWeb-Edu & WT2, 16K Tokens Each) ===", flush=True)
    for cname, idxs, scale in [("K8_x0.3", [8], 0.3), ("K15_x0.3", [15], 0.3), ("K2_x0.3", [2], 0.3)]:
        for i, m in k_layers.items():
            m.l.data.copy_(orig_k_l[i])
        for i in idxs:
            k_layers[i].l.data *= scale
        rfw = eval_chunks_tensor(student, fw_chunks, student_dev)
        rwt = eval_chunks_tensor(student, wt_chunks, student_dev)
        fw_ci = paired_bootstrap_ci(base_fw["items"], rfw["items"])
        wt_ci = paired_bootstrap_ci(base_wt2["items"], rwt["items"])
        dfw, dwt = rfw["ppl"] - base_fw["ppl"], rwt["ppl"] - base_wt2["ppl"]
        print(
            f"  {cname:10s} | FW={rfw['ppl']:6.2f} ({dfw:+6.2f} [{fw_ci[0]:+5.2f},{fw_ci[1]:+5.2f}] {fw_ci[2]:2d}/64) | "
            f"WT2={rwt['ppl']:6.2f} ({dwt:+6.2f} [{wt_ci[0]:+5.2f},{wt_ci[1]:+5.2f}] {wt_ci[2]:2d}/64)",
            flush=True,
        )
        surgery_results.append(
            {
                "name": cname,
                "layers": idxs,
                "scale": scale,
                "fw_ppl": rfw["ppl"],
                "fw_dppl": dfw,
                "fw_ci95": [fw_ci[0], fw_ci[1]],
                "fw_impr": fw_ci[2],
                "wt2_ppl": rwt["ppl"],
                "wt2_dppl": dwt,
                "wt2_ci95": [wt_ci[0], wt_ci[1]],
                "wt2_impr": wt_ci[2],
            }
        )

    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "bpw": target_bpw,
                "steps": max_steps,
                "checkpoint": str(save_path),
                "size_mb": size_mb,
                "fw_baseline_ppl": base_fw["ppl"],
                "fw_baseline_top1": base_fw["top1_acc"],
                "wt2_baseline_ppl": base_wt2["ppl"],
                "wt2_baseline_top1": base_wt2["top1_acc"],
                "generations": gen_logs,
                "top_k_spikes": k_acts[:5],
                "surgery_results": surgery_results,
                "final_train_metrics": history[-1] if history else {},
            },
            f,
            indent=2,
        )
    print(f"\nSaved full report to {report_path}", flush=True)


if __name__ == "__main__":
    main()
