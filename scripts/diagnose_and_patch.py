"""Weight-Space Programming Pass 1: Fast CPU diagnosis of a packed LittleBit-2 checkpoint."""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tinybit.layers import LittleBitLinear
from tinybit.surgeon import (
    inspect_layer_scales,
    load_packed_hf_model,
    profile_activations,
    repetition_score,
)

CHECKPOINT = ROOT / "checkpoints" / "qwen2.5-0.5b-littlebit2-0.5bpw.pt"
MODEL_ID = "Qwen/Qwen2.5-0.5B"

EVAL_TEXTS = [
    "The capital of France is Paris, which is famous for the Eiffel Tower and the Louvre Museum.",
    "In mathematics, the Pythagorean theorem states that in a right triangle, the square of the hypotenuse equals the sum of the squares of the other two sides.",
    "Water boils at 100 degrees Celsius at standard atmospheric pressure and freezes at 0 degrees Celsius.",
    "Question: What is 15 + 27? Answer: 15 + 27 = 42.",
]

PROMPTS = [
    "The capital of France is",
    "Question: What is 12 + 15?\nAnswer:",
    "In 1969, NASA landed humans on the",
    "def fibonacci(n):\n",
]


@torch.no_grad()
def eval_local_ppl(model, tokenizer, texts):
    nlls = []
    for text in texts:
        ids = tokenizer(text, return_tensors="pt").input_ids
        out = model(input_ids=ids, labels=ids)
        nlls.append(out.loss.float().item())
    return math.exp(sum(nlls) / len(nlls)), nlls


@torch.no_grad()
def generate_fast(model, tokenizer, prompt: str, max_new_tokens: int = 24):
    ids = tokenizer(prompt, return_tensors="pt").input_ids
    out = model.generate(
        ids,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        use_cache=True,
        pad_token_id=tokenizer.eos_token_id,
    )
    new_tokens = out[0, ids.shape[1] :].tolist()
    text = tokenizer.decode(new_tokens, skip_special_tokens=True)
    rep = repetition_score(new_tokens, ngram=3)
    return text, rep, new_tokens


def main():
    t0 = time.time()
    print(f"Loading packed checkpoint: {CHECKPOINT}", flush=True)
    model, tokenizer, n_layers = load_packed_hf_model(
        MODEL_ID, str(CHECKPOINT), device="cpu", dtype=torch.float32
    )
    print(f"Loaded {n_layers} packed LittleBit-2 layers in {time.time() - t0:.2f}s\n", flush=True)

    # 1. Scale outlier diagnostics FIRST (instant — no forward pass needed)
    scale_rows = inspect_layer_scales(model)
    print("=== Top 12 Layers by Latent Scale Outlier Ratio (l_max / l_mean) ===", flush=True)
    for r in sorted(scale_rows, key=lambda x: x["l_outlier_ratio"], reverse=True)[:12]:
        print(
            f"  {r['name']:42s} r={r['rank']:3d} "
            f"l_max={r['l_max']:8.4f} l_mean={r['l_mean']:7.4f} "
            f"ratio={r['l_outlier_ratio']:7.2f} h_max={r['h_max']:7.3f} g_max={r['g_max']:7.3f} "
            f"top_k={r['top_l_idx']}",
            flush=True,
        )

    print("\n=== Top 12 Layers by Row/Col Scale Max (max(h_max, g_max)) ===", flush=True)
    for r in sorted(scale_rows, key=lambda x: max(x["h_max"], x["g_max"]), reverse=True)[:12]:
        print(
            f"  {r['name']:42s} h_max={r['h_max']:8.3f} g_max={r['g_max']:8.3f} "
            f"l_max={r['l_max']:8.4f}",
            flush=True,
        )

    # 2. Baseline local perplexity (4 short forward passes)
    t1 = time.time()
    ppl, nlls = eval_local_ppl(model, tokenizer, EVAL_TEXTS)
    print(
        f"\n=== Local Benchmark PPL: {ppl:.2f} (per-text NLLs: {[round(x, 2) for x in nlls]}) "
        f"[{time.time() - t1:.1f}s] ===\n",
        flush=True,
    )

    # 3. Activation spike profiling (1 forward pass)
    sample_ids = tokenizer(EVAL_TEXTS[0], return_tensors="pt").input_ids
    act_rows = profile_activations(model, sample_ids)
    print("=== Top 12 Layers by Activation Max-Abs Spike ===", flush=True)
    for a in sorted(act_rows, key=lambda x: x["max_abs"], reverse=True)[:12]:
        print(
            f"  {a['name']:42s} max_abs={a['max_abs']:9.3f} "
            f"mean_abs={a['mean_abs']:7.4f} l2={a['l2_norm']:9.2f} nan={a['has_nan']}",
            flush=True,
        )

    # 4. Fast KV-cached greedy generations
    print("\n=== Greedy Generations (24 tokens, KV-cached) ===", flush=True)
    for p in PROMPTS:
        t2 = time.time()
        out_text, rep, _ = generate_fast(model, tokenizer, p, max_new_tokens=24)
        print(f"PROMPT: {p!r}", flush=True)
        print(f"OUTPUT: {out_text!r}  (rep3={rep:.2f}, {time.time() - t2:.1f}s)\n", flush=True)


if __name__ == "__main__":
    main()
