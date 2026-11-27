"""Weight-Space Programming Pass 2: Direct Logit Attribution & Surgical Patching
on packed LittleBit-2 Qwen2.5-0.5B (zero gradient descent!).
"""

from __future__ import annotations

import copy
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tinybit.layers import LittleBitLinear
from tinybit.surgeon import (
    edit_latent_scales,
    load_packed_hf_model,
    repetition_score,
)

CHECKPOINT = ROOT / "checkpoints" / "qwen2.5-0.5b-littlebit2-0.5bpw.pt"
PATCHED_OUT = ROOT / "checkpoints" / "qwen2.5-0.5b-littlebit2-0.5bpw-patched.pt"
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

# Loop tokens observed in Pass 1 diagnosis
LOOP_STRINGS = [" 1960", " 1999", " 1930", " 1966", " 1996", " ,", "s", " the"]


@torch.no_grad()
def eval_local_ppl(model, tokenizer, texts) -> float:
    nlls = []
    for text in texts:
        ids = tokenizer(text, return_tensors="pt").input_ids
        out = model(input_ids=ids, labels=ids)
        nlls.append(out.loss.float().item())
    return math.exp(sum(nlls) / len(nlls))


@torch.no_grad()
def eval_generations(model, tokenizer, prompts, max_new_tokens: int = 24):
    outputs = []
    reps = []
    for p in prompts:
        ids = tokenizer(p, return_tensors="pt").input_ids
        out = model.generate(
            ids,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.eos_token_id,
        )
        new_toks = out[0, ids.shape[1] :].tolist()
        text = tokenizer.decode(new_toks, skip_special_tokens=True)
        r = repetition_score(new_toks, ngram=3)
        outputs.append((p, text, r))
        reps.append(r)
    return outputs, sum(reps) / len(reps)


@torch.no_grad()
def compute_loop_latent_attributions(
    model,
    tokenizer,
    prompts: List[str],
) -> List[Tuple[float, str, int]]:
    """Direct Logit Attribution for every latent index k in residual-writing layers
    (mlp.down_proj and self_attn.o_proj) onto the loop-token unembedding direction.
    """
    # Build unembedding direction: mean(loop_token_unembeds) - mean(all_unembeds)
    lm_w = model.lm_head.weight.detach().float()  # [V, d_model]
    loop_ids = []
    for s in LOOP_STRINGS:
        toks = tokenizer.encode(s, add_special_tokens=False)
        if toks:
            loop_ids.append(toks[0])
    loop_ids = sorted(set(loop_ids))
    d_loop = lm_w[loop_ids].mean(dim=0) - lm_w.mean(dim=0)
    d_loop = d_loop / d_loop.norm().clamp(min=1e-8)

    # Capture mean latent activation a_k = ((x * g) @ V_sign) * l for each residual-writing layer
    latent_act_sums: Dict[str, torch.Tensor] = {}
    latent_counts: Dict[str, int] = {}
    hooks = []

    target_layers: Dict[str, LittleBitLinear] = {}
    for name, mod in model.named_modules():
        if isinstance(mod, LittleBitLinear) and (
            name.endswith("mlp.down_proj") or name.endswith("self_attn.o_proj")
        ):
            target_layers[name] = mod

    def make_pre_hook(name: str, layer: LittleBitLinear):
        def _hook(_mod, inp):
            x = inp[0].detach().float()  # [B, T, d_in]
            _, v_sign = layer._get_binary_factors(torch.float32)
            a = ((x * layer.g.float()) @ v_sign) * layer.l.float()  # [B, T, r]
            # Focus on the last token position (next-token prediction)
            a_last = a[:, -1, :].sum(dim=0)  # [r]
            if name not in latent_act_sums:
                latent_act_sums[name] = a_last
                latent_counts[name] = x.shape[0]
            else:
                latent_act_sums[name] += a_last
                latent_counts[name] += x.shape[0]
        return _hook

    for name, layer in target_layers.items():
        hooks.append(layer.register_forward_pre_hook(make_pre_hook(name, layer)))

    try:
        for p in prompts:
            ids = tokenizer(p, return_tensors="pt").input_ids
            model(input_ids=ids)
    finally:
        for h in hooks:
            h.remove()

    # For each layer & latent k: attr = mean(a_k) * ((h * u_k) . d_loop)
    scores: List[Tuple[float, str, int]] = []
    for name, layer in target_layers.items():
        mean_a = latent_act_sums[name] / max(latent_counts[name], 1)  # [r]
        u_sign, _ = layer._get_binary_factors(torch.float32)          # [d_out, r]
        # Output direction matrix W_out = h[:, None] * u_sign  -> [d_out, r]
        proj = (u_sign * layer.h.float().unsqueeze(1)).T @ d_loop     # [r]
        attr = mean_a * proj                                          # [r]
        for k in range(layer.rank):
            scores.append((float(attr[k].item()), name, k))

    scores.sort(key=lambda x: x[0], reverse=True)
    return scores


def main():
    t0 = time.time()
    print(f"Loading packed checkpoint: {CHECKPOINT}", flush=True)
    model, tokenizer, n_layers = load_packed_hf_model(
        MODEL_ID, str(CHECKPOINT), device="cpu", dtype=torch.float32
    )
    print(f"Loaded {n_layers} packed layers in {time.time() - t0:.1f}s\n", flush=True)

    # Save original l scales so we can cleanly test surgical hypotheses
    orig_l = {
        name: mod.l.data.clone()
        for name, mod in model.named_modules()
        if isinstance(mod, LittleBitLinear)
    }

    def restore_scales():
        for name, mod in model.named_modules():
            if isinstance(mod, LittleBitLinear):
                mod.l.data.copy_(orig_l[name])

    # Baseline
    base_ppl = eval_local_ppl(model, tokenizer, EVAL_TEXTS)
    base_gens, base_rep = eval_generations(model, tokenizer, PROMPTS, max_new_tokens=24)
    print(f"=== BASELINE ===\n  Local PPL: {base_ppl:.2f} | Avg 3-gram Rep: {base_rep:.2f}\n", flush=True)

    # Step 1: Direct Logit Attribution onto the repetition-loop direction
    print("Running Direct Logit Attribution across all residual-writing latents...", flush=True)
    scores = compute_loop_latent_attributions(model, tokenizer, PROMPTS)
    total_latents = len(scores)
    print(f"Scored {total_latents} latent directions. Top 15 loop-promoting latents:", flush=True)
    for val, name, k in scores[:15]:
        print(f"  attr={val:+.4f} | {name:36s} | k={k}", flush=True)

    # Step 2: Sweep surgical ablation of top-K loop-promoting latent directions
    print("\n=== Surgical Experiment A: Ablating Top-K Loop-Promoting Latents (l[k] = 0) ===", flush=True)
    best_cfg = None
    best_score = (base_ppl, base_rep)
    best_state_l = {k: v.clone() for k, v in orig_l.items()}

    for K in [10, 30, 80, 150, 300]:
        restore_scales()
        by_layer: Dict[str, List[int]] = {}
        for _, name, k in scores[:K]:
            by_layer.setdefault(name, []).append(k)
        for name, ks in by_layer.items():
            edit_latent_scales(model, name, ks, multiplier=0.0)

        ppl = eval_local_ppl(model, tokenizer, EVAL_TEXTS)
        gens, rep = eval_generations(model, tokenizer, PROMPTS, max_new_tokens=24)
        pct = 100.0 * K / total_latents
        print(f"  K={K:3d} ({pct:.2f}% latents) -> PPL: {ppl:7.2f} (delta {ppl - base_ppl:+.2f}) | Avg Rep: {rep:.2f}", flush=True)
        for p, txt, r in gens[:2]:
            print(f"      {p!r} -> {txt!r} (rep={r:.2f})", flush=True)

        # Track best surgical edit (prioritizing lower PPL without hurting rep, or strong rep drop + PPL drop)
        if ppl < best_score[0]:
            best_score = (ppl, rep)
            best_cfg = f"Ablate top-{K} loop latents ({pct:.2f}%)"
            best_state_l = {
                name: mod.l.data.clone()
                for name, mod in model.named_modules()
                if isinstance(mod, LittleBitLinear)
            }

    # Step 3: Surgical Experiment B — Damping early k_proj activation spikes (layers 0, 1, 8)
    print("\n=== Surgical Experiment B: Damping Early k_proj Activation Spikes ===", flush=True)
    for scale in [0.7, 0.5, 0.3]:
        restore_scales()
        for lname in [
            "model.layers.0.self_attn.k_proj",
            "model.layers.1.self_attn.k_proj",
            "model.layers.8.self_attn.k_proj",
        ]:
            mod = dict(model.named_modules())[lname]
            mod.l.data *= scale
        ppl = eval_local_ppl(model, tokenizer, EVAL_TEXTS)
        _, rep = eval_generations(model, tokenizer, PROMPTS, max_new_tokens=24)
        print(f"  k_proj scale={scale:.1f} -> PPL: {ppl:7.2f} (delta {ppl - base_ppl:+.2f}) | Avg Rep: {rep:.2f}", flush=True)
        if ppl < best_score[0]:
            best_score = (ppl, rep)
            best_cfg = f"Damp k_proj(0,1,8) x{scale}"
            best_state_l = {
                name: mod.l.data.clone()
                for name, mod in model.named_modules()
                if isinstance(mod, LittleBitLinear)
            }

    # Apply best edit and show full before/after
    print("\n=== FINAL SURGERY RESULT ===", flush=True)
    if best_cfg is not None:
        for name, mod in model.named_modules():
            if isinstance(mod, LittleBitLinear):
                mod.l.data.copy_(best_state_l[name])
        print(f"Best surgical patch: {best_cfg}", flush=True)
        print(f"PPL: {base_ppl:.2f} -> {best_score[0]:.2f} | Avg Rep: {base_rep:.2f} -> {best_score[1]:.2f}\n", flush=True)
        gens, _ = eval_generations(model, tokenizer, PROMPTS, max_new_tokens=24)
        for p, txt, r in gens:
            print(f"  PROMPT: {p!r}\n  OUTPUT: {txt!r} (rep={r:.2f})\n", flush=True)
        torch.save(model.state_dict(), PATCHED_OUT)
        print(f"Saved patched checkpoint to: {PATCHED_OUT}", flush=True)
    else:
        print("No single-pass edit improved PPL over baseline — see diagnostics above.", flush=True)


if __name__ == "__main__":
    main()
