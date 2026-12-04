"""Benchmark: Vanilla LittleBit-2 (SVD + Joint-ITQ) vs. Hessian-LittleBit-2 + ARB-X
(AF1 Cholesky Whitening + Joint-ITQ + ARB-X Scale/Sign Refinement + Sequential Block Calibration)
on Qwen2.5-0.5B — ZERO BACKPROPAGATION!

Evaluates both on exact 16K-token Disjoint FineWeb-Edu (skip=50,000) & WikiText-2 + 4 generations.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import os
import sys
import time
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tinybit import (
    LittleBitLinear,
    convert_model_to_littlebit,
    model_memory_report,
    pack_model,
    repetition_score,
)
from tinybit.eval_protocol import eval_token_chunks
from tinybit.hessian_repair import convert_model_hessian_littlebit2

MODEL_ID = "Qwen/Qwen2.5-0.5B"


def build_fineweb_chunks(tokenizer, skip_docs: int, num_chunks: int, seq_len: int = 256) -> torch.Tensor:
    ds = load_dataset(
        "HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True
    ).skip(skip_docs)
    buf, chunks = [], []
    for row in ds:
        text = row.get("text", "")
        if len(text) < 100:
            continue
        buf.extend(tokenizer.encode(text, add_special_tokens=False) + [tokenizer.eos_token_id])
        while len(buf) >= seq_len and len(chunks) < num_chunks:
            chunks.append(torch.tensor(buf[:seq_len], dtype=torch.long))
            buf = buf[seq_len:]
        if len(chunks) >= num_chunks:
            break
    return torch.stack(chunks)


def build_wt2_chunks(tokenizer, num_chunks: int = 64, seq_len: int = 256) -> torch.Tensor:
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    sep = tokenizer.encode("\n\n", add_special_tokens=False)
    buf, chunks = [], []
    for row in ds:
        if not row["text"].strip():
            continue
        buf.extend(tokenizer.encode(row["text"], add_special_tokens=False) + sep)
        while len(buf) >= seq_len and len(chunks) < num_chunks:
            chunks.append(torch.tensor(buf[:seq_len], dtype=torch.long))
            buf = buf[seq_len:]
        if len(chunks) >= num_chunks:
            break
    return torch.stack(chunks)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bpw", type=float, default=1.0)
    p.add_argument("--cal-chunks", type=int, default=32)
    p.add_argument("--arb-iters", type=int, default=5)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    print(f"Running Hessian-LittleBit-2 + ARB-X (ZERO BACKPROP) @ {args.bpw} BPW on {device}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Calibration chunks (skip=0..32) + Locked Held-Out Test Sets (skip=50,000 + WT2)
    cal_chunks = build_fineweb_chunks(tokenizer, skip_docs=0, num_chunks=args.cal_chunks, seq_len=256)
    fw_test = build_fineweb_chunks(tokenizer, skip_docs=50000, num_chunks=64, seq_len=256)
    wt_test = build_wt2_chunks(tokenizer, num_chunks=64, seq_len=256)

    # 1. Dense FP16 Baseline (also gives us exact Dense FineWeb PPL!)
    dense = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=dtype).to(device)
    dense.eval()
    r_dense_fw = eval_token_chunks(dense, fw_test, device)
    r_dense_wt = eval_token_chunks(dense, wt_test, device)
    print(
        f"\n[Dense FP16]   FW PPL={r_dense_fw['ppl']:.2f} (Top1={100*r_dense_fw['top1_acc']:.2f}%) | "
        f"WT2 PPL={r_dense_wt['ppl']:.2f} (Top1={100*r_dense_wt['top1_acc']:.2f}%)",
        flush=True,
    )

    # 2. Vanilla LittleBit-2 (init only, zero QAT)
    t0 = time.time()
    m_van = copy.deepcopy(dense)
    rep_van = convert_model_to_littlebit(m_van, target_bpw=args.bpw, use_itq=True, itq_iters=30)
    r_van_fw = eval_token_chunks(m_van, fw_test, device)
    r_van_wt = eval_token_chunks(m_van, wt_test, device)
    print(
        f"[Vanilla LB2]  FW PPL={r_van_fw['ppl']:.2f} (Top1={100*r_van_fw['top1_acc']:.2f}%) | "
        f"WT2 PPL={r_van_wt['ppl']:.2f} (Top1={100*r_van_wt['top1_acc']:.2f}%) [{time.time()-t0:.1f}s]",
        flush=True,
    )
    del m_van
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 3. Hessian-LittleBit-2 + ARB-X (AF1 Cholesky Whitening + Joint-ITQ + ARB-X Bit-Flipping, ZERO BACKPROP!)
    t1 = time.time()
    m_hes = dense  # reuse memory
    rep_hes = convert_model_hessian_littlebit2(
        m_hes,
        cal_chunks=cal_chunks,
        target_bpw=args.bpw,
        use_itq=True,
        itq_iters=30,
        arb_iters=args.arb_iters,
        flip_u_signs=True,
        batch_size=4,
        verbose=True,
    )
    elapsed = time.time() - t1

    # Pack to true 1-bit uint8 + FP16 scales
    pack_model(m_hes, scale_dtype=torch.float16)
    mem = model_memory_report(m_hes)
    r_hes_fw = eval_token_chunks(m_hes, fw_test, device)
    r_hes_wt = eval_token_chunks(m_hes, wt_test, device)
    print(
        f"\n[Hessian-LB2 + ARB-X (0 backprop, {elapsed:.1f}s)]\n"
        f"  Locked FW  PPL={r_hes_fw['ppl']:.2f} (Top1={100*r_hes_fw['top1_acc']:.2f}%)\n"
        f"  Locked WT2 PPL={r_hes_wt['ppl']:.2f} (Top1={100*r_hes_wt['top1_acc']:.2f}%)\n"
        f"  Packed size   ={mem}",
        flush=True,
    )

    # Sample generations
    prompts = [
        "The capital of France is",
        "Question: What is 12 + 15?\nAnswer:",
        "In 1969, NASA landed humans on the",
        "def fibonacci(n):\n",
    ]
    print("\n=== Greedy Generations (32 tokens, ZERO BACKPROP) ===", flush=True)
    gens = []
    for pr in prompts:
        ids = tokenizer(pr, return_tensors="pt").input_ids.to(device)
        out = m_hes.generate(
            ids, max_new_tokens=32, do_sample=False, use_cache=True, pad_token_id=tokenizer.eos_token_id
        )
        new_toks = out[0, ids.shape[1] :].tolist()
        txt = tokenizer.decode(new_toks, skip_special_tokens=True)
        r3 = repetition_score(new_toks, ngram=3)
        print(f"  PROMPT: {pr!r}\n  OUTPUT: {txt!r} (rep3={r3:.2f})\n", flush=True)
        gens.append({"prompt": pr, "output": txt, "rep3": r3})

    save_path = f"qwen2.5-0.5b-hessian-lb2-arbx-{args.bpw}bpw-ptq.pt"
    torch.save(m_hes.state_dict(), save_path)
    print(f"Saved zero-backprop packed checkpoint: {save_path} ({os.path.getsize(save_path)/(1024**2):.2f} MiB)", flush=True)

    out_json = f"hessian_lb2_arbx_{args.bpw}bpw_report.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "bpw": args.bpw,
                "cal_chunks": args.cal_chunks,
                "arb_iters": args.arb_iters,
                "elapsed_sec": elapsed,
                "dense_fw_ppl": r_dense_fw["ppl"],
                "dense_wt2_ppl": r_dense_wt["ppl"],
                "vanilla_lb2_fw_ppl": r_van_fw["ppl"],
                "vanilla_lb2_wt2_ppl": r_van_wt["ppl"],
                "hessian_lb2_fw_ppl": r_hes_fw["ppl"],
                "hessian_lb2_fw_top1": r_hes_fw["top1_acc"],
                "hessian_lb2_wt2_ppl": r_hes_wt["ppl"],
                "hessian_lb2_wt2_top1": r_hes_wt["top1_acc"],
                "memory_mib": mem,
                "generations": gens,
            },
            f,
            indent=2,
        )
    print(f"Saved benchmark report to {out_json}", flush=True)


if __name__ == "__main__":
    main()
