"""Experiment F: Matched-Budget (5-Trial) Contrastive Latent-Subspace Loop Surgery
vs. Matched-Budget Random Subspace Search & Random Layer-Scale Search on 1.0-BPW LittleBit-2.

Addresses Upgrades #1 and #3:
  #1: Fair matched-budget iterative calibration feedback (exact 5 trials per method on a
      6-prompt + 16-chunk calibration set; locked test sets never seen during selection).
  #3: Targeted individual latent-subspace edits (`ablate_latent_indices` on specific `l[k]`
      entries in residual-writing projections) rather than uniform whole-layer scaling.

Evaluates frozen patches on:
  - 12 UNSEEN held-out prompts (3-gram repetition rate + Distinct-3 diversity + text outputs)
  - Locked Disjoint FineWeb-Edu (64x256, skip=50,000) with 95% paired bootstrap CI + Holm p
  - Locked WikiText-2 (64x256) with 95% paired bootstrap CI + Holm p
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from datasets import load_dataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tinybit.eval_protocol import (
    apply_declarative_patch,
    eval_token_chunks,
    holm_bonferroni_adjust,
    paired_bootstrap_stats,
    sha256_file,
    sha256_tensor,
)
from tinybit.layers import LittleBitLinear
from tinybit.surgeon import load_packed_hf_model, repetition_score

MODEL_ID = "Qwen/Qwen2.5-0.5B"

# 6 Calibration Prompts (used ONLY during diagnosis & 5-trial selection)
CAL_PROMPTS = [
    "The capital of France is",
    "Question: What is 12 + 15?\nAnswer:",
    "In 1969, NASA landed humans on the",
    "def fibonacci(n):\n",
    "Water boils at a temperature of",
    "The largest planet in our solar system is",
]

# 12 LOCKED Held-Out Prompts (NEVER seen during diagnosis or 5-trial selection!)
TEST_PROMPTS = [
    "The capital of Japan is",
    "Question: What is 24 + 19?\nAnswer:",
    "Photosynthesis is the process by which plants",
    "def is_prime(n):\n",
    "Albert Einstein is best known for",
    "The Pacific Ocean is located between",
    "In computer science, a binary tree is",
    "The human heart pumps blood through",
    "Question: If a car travels 60 miles in 1 hour, how far in 2 hours?\nAnswer:",
    "The Great Wall of China was built to",
    "Gravity causes objects on Earth to",
    "class LinkedList:\n    def __init__(self):",
]


def distinct_n(token_ids: List[int], n: int = 3) -> float:
    if len(token_ids) < n:
        return 1.0
    ngrams = [tuple(token_ids[i : i + n]) for i in range(len(token_ids) - n + 1)]
    return len(set(ngrams)) / max(len(ngrams), 1)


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


@torch.no_grad()
def eval_prompts(model, tokenizer, prompts: List[str], device: torch.device, max_new_tokens: int = 32) -> Dict:
    model.eval()
    reps, dists, texts = [], [], []
    for p in prompts:
        ids = tokenizer(p, return_tensors="pt").input_ids.to(device)
        out = model.generate(
            ids,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.eos_token_id,
        )
        new_toks = out[0, ids.shape[1] :].tolist()
        r3 = repetition_score(new_toks, ngram=3)
        d3 = distinct_n(new_toks, n=3)
        reps.append(r3)
        dists.append(d3)
        texts.append({"prompt": p, "output": tokenizer.decode(new_toks, skip_special_tokens=True), "rep3": r3, "dist3": d3})
    return {
        "avg_rep3": sum(reps) / len(reps),
        "avg_dist3": sum(dists) / len(dists),
        "samples": texts,
    }


@torch.no_grad()
def contrastive_loop_latent_attribution(
    model,
    tokenizer,
    cal_prompts: List[str],
    device: torch.device,
    max_new_tokens: int = 32,
) -> List[Tuple[float, str, int]]:
    """Score every individual latent index k in residual-writing projections
    (mlp.down_proj and self_attn.o_proj) by its CONTRASTIVE attribution to
    repeated tokens vs. non-repeated tokens during calibration generations.

    High positive score = latent k specifically pushes the repeated token's logit
    higher at loop positions compared to normal positions.
    """
    model.eval()
    lm_w = model.lm_head.weight.detach().float()  # [V, d_model]

    target_layers: Dict[str, LittleBitLinear] = {
        name: mod
        for name, mod in model.named_modules()
        if isinstance(mod, LittleBitLinear)
        and (name.endswith("mlp.down_proj") or name.endswith("self_attn.o_proj"))
    }

    # Accumulators per layer: [r]
    loop_attr = {name: torch.zeros(mod.rank, device=device) for name, mod in target_layers.items()}
    norm_attr = {name: torch.zeros(mod.rank, device=device) for name, mod in target_layers.items()}
    n_loop_pos = 0
    n_norm_pos = 0

    # Generate trajectories on calibration prompts first
    trajectories = []
    for p in cal_prompts:
        ids = tokenizer(p, return_tensors="pt").input_ids.to(device)
        out = model.generate(
            ids,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.eos_token_id,
        )
        trajectories.append((ids.shape[1], out))

    # Pre-cache layer output direction matrices W_out = h[:, None] * U_sign -> [d_out, r]
    w_out_cache: Dict[str, torch.Tensor] = {}
    for name, mod in target_layers.items():
        u_sign, _ = mod._get_binary_factors(torch.float32)
        w_out_cache[name] = (u_sign * mod.h.float().unsqueeze(1)).to(device)

    for prompt_len, seq in trajectories:
        seq_list = seq[0].tolist()
        # Identify loop positions: generated token t that appeared in the last 6 tokens
        loop_mask = torch.zeros(seq.shape[1] - 1, dtype=torch.bool, device=device)
        norm_mask = torch.zeros(seq.shape[1] - 1, dtype=torch.bool, device=device)
        for pos in range(max(0, prompt_len - 1), seq.shape[1] - 1):
            next_tok = seq_list[pos + 1]
            window = seq_list[max(0, pos - 5) : pos + 1]
            if next_tok in window:
                loop_mask[pos] = True
            else:
                norm_mask[pos] = True

        n_l = int(loop_mask.sum().item())
        n_n = int(norm_mask.sum().item())
        if n_l == 0 and n_n == 0:
            continue
        n_loop_pos += n_l
        n_norm_pos += n_n

        # Target unembedding vectors for each next-token position: [T-1, d_model]
        next_ids = seq[0, 1:]
        u_next = lm_w[next_ids]  # [T-1, d_model]

        # Capture latent activations a = ((x * g) @ V_sign) * l via pre-hooks
        captured: Dict[str, torch.Tensor] = {}
        hooks = []

        def make_pre_hook(lname: str, lmod: LittleBitLinear):
            def _hook(_m, inp):
                x = inp[0].detach().float()[0, :-1, :]  # [T-1, d_in]
                _, v_sign = lmod._get_binary_factors(torch.float32)
                a = ((x * lmod.g.float()) @ v_sign) * lmod.l.float()  # [T-1, r]
                captured[lname] = a
            return _hook

        for name, mod in target_layers.items():
            hooks.append(mod.register_forward_pre_hook(make_pre_hook(name, mod)))

        try:
            model(input_ids=seq)
        finally:
            for h in hooks:
                h.remove()

        # Contrastive attribution per layer & latent k:
        # proj[t, k] = (w_out[:, k] . u_next[t]) -> u_next @ w_out  [T-1, r]
        for name, a in captured.items():
            proj = u_next @ w_out_cache[name]  # [T-1, r]
            contrib = a * proj                 # [T-1, r]
            if n_l > 0:
                loop_attr[name] += contrib[loop_mask].sum(dim=0)
            if n_n > 0:
                norm_attr[name] += contrib[norm_mask].sum(dim=0)

    scores: List[Tuple[float, str, int]] = []
    for name in target_layers:
        mean_l = loop_attr[name] / max(n_loop_pos, 1)
        mean_n = norm_attr[name] / max(n_norm_pos, 1)
        diff = mean_l - mean_n
        for k in range(diff.numel()):
            scores.append((float(diff[k].item()), name, k))

    scores.sort(key=lambda x: x[0], reverse=True)
    return scores


def make_subspace_patch(
    name: str,
    ckpt_name: str,
    ckpt_sha: str,
    selected: List[Tuple[float, str, int]],
    factor: float,
    rationale: str,
) -> Dict:
    by_layer: Dict[str, List[int]] = {}
    for _, lname, k in selected:
        by_layer.setdefault(lname, []).append(k)
    return {
        "experiment": name,
        "base_checkpoint": ckpt_name,
        "base_checkpoint_sha256": ckpt_sha,
        "rationale": rationale,
        "operation": "ablate_latent_indices",
        "targets": [
            {"module": lname, "indices": sorted(ks), "factor": factor}
            for lname, ks in sorted(by_layer.items())
        ],
        "factor": factor,
        "training_steps": 0,
        "optimizer": None,
    }


def snapshot_l(model) -> Dict[str, torch.Tensor]:
    return {
        name: mod.l.data.clone()
        for name, mod in model.named_modules()
        if isinstance(mod, LittleBitLinear)
    }


def restore_l(model, snap: Dict[str, torch.Tensor]) -> None:
    for name, mod in model.named_modules():
        if name in snap:
            mod.l.data.copy_(snap[name])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, default=None)
    p.add_argument("--out", type=str, default="exp_f_subspace_audit.json")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    if args.checkpoint:
        ckpt = Path(args.checkpoint)
    else:
        hits = glob.glob("/kaggle/input/**/*1.0bpw*.pt", recursive=True)
        if not hits:
            hits = [str(ROOT / "checkpoints" / "qwen2.5-0.5b-littlebit2-1.0bpw-fineweb-1000steps.pt")]
        ckpt = Path(hits[0])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    ckpt_sha = sha256_file(ckpt)

    print(f"Loading 1.0-BPW checkpoint on {device}: {ckpt}", flush=True)
    model, tokenizer, _ = load_packed_hf_model(MODEL_ID, str(ckpt), device=str(device), dtype=dtype)
    snap = snapshot_l(model)

    # Build calibration chunks (skip=15,000) & LOCKED held-out test chunks (skip=50,000 + WT2)
    cal_chunks = build_fineweb_chunks(tokenizer, skip_docs=15000, num_chunks=16, seq_len=256)
    fw_test = build_fineweb_chunks(tokenizer, skip_docs=50000, num_chunks=64, seq_len=256)
    wt_test = build_wt2_chunks(tokenizer, num_chunks=64, seq_len=256)

    # Baseline calibration metrics (used to score all 5-trial candidates fairly)
    base_cal_ppl = eval_token_chunks(model, cal_chunks, device)["ppl"]
    base_cal_gen = eval_prompts(model, tokenizer, CAL_PROMPTS, device)
    print(
        f"Calibration Baseline | Cal PPL={base_cal_ppl:.2f} | "
        f"Cal Rep3={base_cal_gen['avg_rep3']:.3f} | Cal Dist3={base_cal_gen['avg_dist3']:.3f}\n",
        flush=True,
    )

    def cal_objective(cal_rep3: float, cal_ppl: float) -> float:
        """Lower is better: minimize repetition while penalizing PPL degradation > +2.0."""
        ppl_pen = max(0.0, cal_ppl - base_cal_ppl) * 0.05
        if cal_ppl > base_cal_ppl + 4.0:
            ppl_pen += 10.0  # Reject gibberish edits
        return cal_rep3 + ppl_pen

    # =========================================================================
    # METHOD 1: Contrastive Latent-Subspace Surgery (5-Trial Calibration Budget)
    # =========================================================================
    print("Running Contrastive Repetition-Loop Attribution on 6 calibration prompts...", flush=True)
    scores = contrastive_loop_latent_attribution(model, tokenizer, CAL_PROMPTS, device)
    print("Top 10 contrastive loop-reinforcing latents:", flush=True)
    for val, lname, k in scores[:10]:
        print(f"  diff={val:+.4f} | {lname:36s} | k={k}", flush=True)

    subspace_trials = [
        ("Contrastive_K15_x0.0", 15, 0.0),
        ("Contrastive_K40_x0.0", 40, 0.0),
        ("Contrastive_K80_x0.0", 80, 0.0),
        ("Contrastive_K80_x0.3", 80, 0.3),
        ("Contrastive_K150_x0.5", 150, 0.5),
    ]
    best_c_obj = float("inf")
    best_c_patch = None
    c_trial_logs = []

    print("\n--- Method 1: Contrastive Subspace Surgery (5 Calibration Trials) ---", flush=True)
    for tname, K, fac in subspace_trials:
        restore_l(model, snap)
        patch = make_subspace_patch(
            tname,
            ckpt.name,
            ckpt_sha,
            scores[:K],
            fac,
            f"Damp top-{K} contrastive loop-reinforcing latents by {fac}.",
        )
        apply_declarative_patch(model, patch, expected_ckpt_sha256=ckpt_sha)
        cppl = eval_token_chunks(model, cal_chunks, device)["ppl"]
        cgen = eval_prompts(model, tokenizer, CAL_PROMPTS, device)
        obj = cal_objective(cgen["avg_rep3"], cppl)
        print(f"  {tname:22s} | Cal PPL={cppl:6.2f} ({cppl-base_cal_ppl:+5.2f}) | Rep3={cgen['avg_rep3']:.3f} | Dist3={cgen['avg_dist3']:.3f} | obj={obj:.3f}", flush=True)
        c_trial_logs.append({"name": tname, "cal_ppl": cppl, "cal_rep3": cgen["avg_rep3"], "obj": obj})
        if obj < best_c_obj:
            best_c_obj = obj
            best_c_patch = patch

    # =========================================================================
    # METHOD 2: Matched-Budget Random Subspace Search (5 Calibration Trials)
    # =========================================================================
    rng = random.Random(args.seed)
    best_rs_sub_obj = float("inf")
    best_rs_sub_patch = None
    print("\n--- Method 2: Random Subspace Search (5 Calibration Trials, Matched K & Factor) ---", flush=True)
    for i, (_, K, fac) in enumerate(subspace_trials):
        restore_l(model, snap)
        rand_sel = rng.sample(scores, K)
        tname = f"RandSubspace_{i}_K{K}_x{fac}"
        patch = make_subspace_patch(tname, ckpt.name, ckpt_sha, rand_sel, fac, "Random latent subset control.")
        apply_declarative_patch(model, patch, expected_ckpt_sha256=ckpt_sha)
        cppl = eval_token_chunks(model, cal_chunks, device)["ppl"]
        cgen = eval_prompts(model, tokenizer, CAL_PROMPTS, device)
        obj = cal_objective(cgen["avg_rep3"], cppl)
        print(f"  {tname:28s} | Cal PPL={cppl:6.2f} ({cppl-base_cal_ppl:+5.2f}) | Rep3={cgen['avg_rep3']:.3f} | Dist3={cgen['avg_dist3']:.3f} | obj={obj:.3f}", flush=True)
        if obj < best_rs_sub_obj:
            best_rs_sub_obj = obj
            best_rs_sub_patch = patch

    # =========================================================================
    # METHOD 3: Matched-Budget Random Layer-Scale Search (5 Calibration Trials)
    # =========================================================================
    all_lb = [n for n, m in model.named_modules() if isinstance(m, LittleBitLinear)]
    best_rs_lay_obj = float("inf")
    best_rs_lay_patch = None
    print("\n--- Method 3: Random Layer-Scale Search (5 Calibration Trials) ---", flush=True)
    for i in range(5):
        restore_l(model, snap)
        mod_name = rng.choice(all_lb)
        fac = rng.choice([0.5, 0.7, 0.85, 0.9, 1.1])
        patch = {
            "experiment": f"RandLayer_{i}",
            "base_checkpoint": ckpt.name,
            "base_checkpoint_sha256": ckpt_sha,
            "operation": "scale_latent_vector",
            "targets": [{"module": mod_name, "parameter": "l"}],
            "factor": fac,
            "training_steps": 0,
            "optimizer": None,
        }
        apply_declarative_patch(model, patch, expected_ckpt_sha256=ckpt_sha)
        cppl = eval_token_chunks(model, cal_chunks, device)["ppl"]
        cgen = eval_prompts(model, tokenizer, CAL_PROMPTS, device)
        obj = cal_objective(cgen["avg_rep3"], cppl)
        print(f"  RandLayer_{i} ({mod_name.split('.')[2]}.{mod_name.split('.')[-1]} x{fac}) | Cal PPL={cppl:6.2f} | Rep3={cgen['avg_rep3']:.3f} | obj={obj:.3f}", flush=True)
        if obj < best_rs_lay_obj:
            best_rs_lay_obj = obj
            best_rs_lay_patch = patch

    # =========================================================================
    # LOCKED HELD-OUT AUDIT (12 Unseen Prompts + 16K FineWeb + 16K WT2)
    # =========================================================================
    eval_methods = [
        ("Baseline", None),
        ("Contrastive_Subspace_Best5", best_c_patch),
        ("Random_Subspace_Best5", best_rs_sub_patch),
        ("Random_Layer_Best5", best_rs_lay_patch),
    ]

    print(
        f"\n================ LOCKED HELD-OUT AUDIT ================\n"
        f"FW Hash={sha256_tensor(fw_test)[:12]} | WT2 Hash={sha256_tensor(wt_test)[:12]} | 12 Unseen Prompts\n",
        flush=True,
    )

    base_fw, base_wt = None, None
    audit_rows = []

    for mname, patch in eval_methods:
        restore_l(model, snap)
        dw = apply_declarative_patch(model, patch, expected_ckpt_sha256=ckpt_sha) if patch else 0.0
        rfw = eval_token_chunks(model, fw_test, device)
        rwt = eval_token_chunks(model, wt_test, device)
        rgen = eval_prompts(model, tokenizer, TEST_PROMPTS, device)

        if base_fw is None:
            base_fw, base_wt = rfw, rwt
            fw_st = {"ci95": [0.0, 0.0], "p_raw": 1.0, "chunks_improved": 0}
            wt_st = {"ci95": [0.0, 0.0], "p_raw": 1.0, "chunks_improved": 0}
        else:
            fw_st = paired_bootstrap_stats(base_fw["items"], rfw["items"])
            wt_st = paired_bootstrap_stats(base_wt["items"], rwt["items"])

        audit_rows.append(
            {
                "method": mname,
                "patch_name": patch["experiment"] if patch else "None",
                "dw": dw,
                "test_rep3": rgen["avg_rep3"],
                "test_dist3": rgen["avg_dist3"],
                "fw_ppl": rfw["ppl"],
                "fw_dppl": rfw["ppl"] - base_fw["ppl"],
                "fw_top1": rfw["top1_acc"],
                "fw_ci95": fw_st["ci95"],
                "fw_p_raw": fw_st["p_raw"],
                "fw_impr": fw_st["chunks_improved"],
                "wt_ppl": rwt["ppl"],
                "wt_dppl": rwt["ppl"] - base_wt["ppl"],
                "wt_top1": rwt["top1_acc"],
                "wt_ci95": wt_st["ci95"],
                "wt_p_raw": wt_st["p_raw"],
                "wt_impr": wt_st["chunks_improved"],
                "sample_outputs": rgen["samples"][:4],
            }
        )

    fw_ph = holm_bonferroni_adjust([r["fw_p_raw"] for r in audit_rows[1:]])
    wt_ph = holm_bonferroni_adjust([r["wt_p_raw"] for r in audit_rows[1:]])
    audit_rows[0]["fw_p_holm"] = 1.0
    audit_rows[0]["wt_p_holm"] = 1.0
    for i, r in enumerate(audit_rows[1:]):
        r["fw_p_holm"] = fw_ph[i]
        r["wt_p_holm"] = wt_ph[i]

    hdr = (
        f"{'Method':28s} | {'||dW||':>6s} | {'Rep3':>5s} {'Dist3':>5s} | "
        f"{'FW PPL':>7s} {'dPPL':>6s} {'p_h':>5s} | {'WT2 PPL':>7s} {'dPPL':>6s} {'p_h':>5s}"
    )
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)
    for r in audit_rows:
        print(
            f"{r['method']:28s} | {r['dw']:6.2f} | {r['test_rep3']:5.3f} {r['test_dist3']:5.3f} | "
            f"{r['fw_ppl']:7.2f} {r['fw_dppl']:+6.2f} {r['fw_p_holm']:5.3f} | "
            f"{r['wt_ppl']:7.2f} {r['wt_dppl']:+6.2f} {r['wt_p_holm']:5.3f}",
            flush=True,
        )

    print("\n--- Side-by-Side Unseen Prompt Samples (Baseline vs Contrastive Subspace) ---", flush=True)
    for b_s, c_s in zip(audit_rows[0]["sample_outputs"], audit_rows[1]["sample_outputs"]):
        print(f"PROMPT: {b_s['prompt']!r}", flush=True)
        print(f"  BASE (rep3={b_s['rep3']:.2f}): {b_s['output']!r}", flush=True)
        print(f"  EDIT (rep3={c_s['rep3']:.2f}): {c_s['output']!r}\n", flush=True)

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(
            {
                "checkpoint": str(ckpt),
                "checkpoint_sha256": ckpt_sha,
                "fw_test_sha256": sha256_tensor(fw_test),
                "wt_test_sha256": sha256_tensor(wt_test),
                "best_contrastive_patch": best_c_patch,
                "best_random_subspace_patch": best_rs_sub_patch,
                "best_random_layer_patch": best_rs_lay_patch,
                "audit_results": audit_rows,
            },
            f,
            indent=2,
        )
    print(f"Saved Experiment F locked audit to: {Path(args.out).resolve()}", flush=True)


if __name__ == "__main__":
    main()
