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

STUDENT_ID = "Qwen/Qwen2.5-0.5B"
TEACHER_ID = "Qwen/Qwen2.5-3B"
TARGET_BPW = 0.5
ITQ_ITERS = 30
SEQ_LEN = 256
MAX_STEPS = 1000
SAVE_PATH = Path("qwen2.5-0.5b-littlebit2-0.5bpw-fineweb-1000steps.pt")
REPORT_PATH = Path("fineweb_1000steps_report.json")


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
def eval_wt2_64(model, tokenizer, device: torch.device, batch_size: int = 8) -> Dict:
    """Evaluate on the exact same 64 WikiText-2 test chunks (16,384 tokens) as C3/C4."""
    model.eval()
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    wt2_text = "\n\n".join(x for x in ds["text"] if x.strip())
    wt2_ids = tokenizer(wt2_text, return_tensors="pt").input_ids[0]
    chunks = torch.stack(
        [wt2_ids[i : i + 256] for i in range(0, min(len(wt2_ids) - 256, 64 * 256), 256)]
    )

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
        f"GPUs detected: {n_gpus} (CC {cc_major}.x) | student={student_dev} | teacher=cuda:{teacher_gpu} | "
        f"dtype={compute_dtype} | bs={batch_size} x accum={grad_accum} | steps={MAX_STEPS}",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(STUDENT_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 1. Load & compress student with LittleBit-2 (Dual-SVID + Joint-ITQ)
    t0 = time.time()
    student = AutoModelForCausalLM.from_pretrained(STUDENT_ID, dtype=compute_dtype).to(student_dev)
    rep = convert_model_to_littlebit(
        student, target_bpw=TARGET_BPW, use_itq=True, itq_iters=ITQ_ITERS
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

    # 3. Run 1,000-step FineWeb-Edu QAT + Teacher Distillation
    # Use pure FP32 on T4 (CC < 8) to prevent FP16 activation overflow (max 65504) during QAT;
    # Ampere+ (CC >= 8) uses native bfloat16 safely.
    use_student_amp = cc_major >= 8
    t_train = time.time()
    trainer = QATDistillationTrainer(
        student=student,
        teacher=teacher,
        config=DistillationConfig(
            lr_latent=2e-4,
            lr_scale=1e-3,
            lr_other=5e-5,
            temperature=2.0,
            kl_alpha=0.7,
            grad_accum_steps=grad_accum,
            max_steps=MAX_STEPS,
            warmup_steps=50,
            log_every=50,
            use_amp=use_student_amp,
            amp_dtype=torch.bfloat16,
        ),
        device=student_dev,
    )
    history = trainer.train(fineweb_batch_stream(tokenizer, seq_len=SEQ_LEN, batch_size=batch_size))
    print(f"\nFinished {MAX_STEPS} QAT steps in {(time.time() - t_train) / 60:.1f} min", flush=True)

    # Free teacher before packing & eval
    del teacher, trainer
    gc.collect()
    torch.cuda.empty_cache()

    # 4. Pack to 1-bit uint8 + FP16 scales AND cast non-LittleBit params (embeddings) to FP16 (~281 MB!)
    student.gradient_checkpointing_disable()
    student.config.use_cache = True
    n_packed = pack_model(student, scale_dtype=torch.float16)
    for mod in student.modules():
        if not isinstance(mod, LittleBitLinear):
            for p in mod.parameters(recurse=False):
                if p.is_floating_point():
                    p.data = p.data.half()

    mem = model_memory_report(student)
    torch.save(student.state_dict(), SAVE_PATH)
    size_mb = os.path.getsize(SAVE_PATH) / (1024**2)
    print(f"\nPacked {n_packed} linear projections -> {mem}", flush=True)
    print(f"Saved compact FP16-embed checkpoint: {SAVE_PATH} ({size_mb:.2f} MB on disk)\n", flush=True)

    # 5. Evaluate 1,000-step checkpoint on 64 WT2 chunks + sample generations
    base_wt2 = eval_wt2_64(student, tokenizer, student_dev)
    print(
        f"=== 1,000-Step FineWeb-Edu 0.5-BPW Baseline ===\n"
        f"  WT2 PPL (16K tokens): {base_wt2['ppl']:.2f} | Top-1 Acc: {100*base_wt2['top1_acc']:.2f}%\n",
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

    # 6. Autonomous Weight-Space Profiling + Surgery Verification on the NEW checkpoint!
    sample_ids = tokenizer(prompts[0], return_tensors="pt").input_ids.to(student_dev)
    act_rows = profile_activations(student, sample_ids)
    k_acts = sorted(
        [a for a in act_rows if a["name"].endswith("self_attn.k_proj")],
        key=lambda x: x["max_abs"],
        reverse=True,
    )
    print("=== Top 5 k_proj Activation Spikes on 1,000-Step Checkpoint ===", flush=True)
    for a in k_acts[:5]:
        print(f"  {a['name']:36s} max_abs={a['max_abs']:8.2f} l2={a['l2_norm']:8.2f}", flush=True)

    top_auto_idx = int(k_acts[0]["name"].split(".")[2])
    k_layers = {
        idx: dict(student.named_modules())[f"model.layers.{idx}.self_attn.k_proj"]
        for idx in range(24)
    }
    orig_k_l = {idx: mod.l.data.clone() for idx, mod in k_layers.items()}

    surgery_results = []
    print("\n=== Autonomous Surgery Check on 1,000-Step Checkpoint (64 WT2 Chunks) ===", flush=True)
    test_conds = [
        (f"auto_top1_k{top_auto_idx}_x0.3", [top_auto_idx], 0.3),
        ("k8_x0.3", [8], 0.3),
        ("k2_x0.3_ctrl", [2], 0.3),
    ]
    seen_names = set()
    for cname, idxs, scale in test_conds:
        if cname in seen_names:
            continue
        seen_names.add(cname)
        for i, m in k_layers.items():
            m.l.data.copy_(orig_k_l[i])
        for i in idxs:
            k_layers[i].l.data *= scale
        r = eval_wt2_64(student, tokenizer, student_dev)
        ci_lo, ci_hi, imp = paired_bootstrap_ci(base_wt2["items"], r["items"])
        dppl = r["ppl"] - base_wt2["ppl"]
        print(
            f"  {cname:22s} | PPL={r['ppl']:7.2f} | dPPL={dppl:+7.2f} | "
            f"95% CI=[{ci_lo:+6.2f}, {ci_hi:+6.2f}] | Impr={imp:2d}/64 | Top1={100*r['top1_acc']:.2f}%",
            flush=True,
        )
        surgery_results.append(
            {
                "name": cname,
                "layers": idxs,
                "scale": scale,
                "ppl": r["ppl"],
                "dppl": dppl,
                "ci95": [ci_lo, ci_hi],
                "chunks_improved": imp,
                "top1": r["top1_acc"],
            }
        )

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {
                "steps": MAX_STEPS,
                "checkpoint": str(SAVE_PATH),
                "size_mb": size_mb,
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
    print(f"\nSaved full report to {REPORT_PATH}", flush=True)


if __name__ == "__main__":
    main()
