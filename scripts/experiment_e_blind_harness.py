"""Experiment E: Blind Weight-Space Repair Harness.

Strictly separates a small calibration interface from locked held-out test sets:

  Stage 1 (`--mode calibrate`):
    Exposes ONLY a 16-chunk calibration slice (disjoint from all held-out test sets)
    and generic per-layer weight/activation summaries. Reveals NO held-out test metrics
    and NO pre-selected layers (K8/K15).

  Stage 2 (External / Autonomous Programmer):
    Inspects `calibration_packet.json`, formulates a hypothesis, and writes a frozen
    declarative JSON patch (with rationale, targets, operation, factor, checkpoint SHA-256).

  Stage 3 & 4 (`--mode evaluate --patch <patch.json>`):
    Applies the frozen declarative patch to the immutable checkpoint and benchmarks it on
    LOCKED held-out Disjoint FineWeb-Edu (64x256, skip=50,000) and WikiText-2 (64x256)
    against:
      - Baseline (no edit)
      - K8 x 0.3 (prior manual baseline)
      - K15 x 0.3 (prior manual baseline)
      - Norm-Matched Random Layer (exact ||ΔW||_F matched to the agent's patch)
      - Random-Search Baseline (best of N=5 random edits selected on the SAME 16-chunk calibration set)
    Reports exact token hashes, paired 95% bootstrap CIs, and Holm-Bonferroni adjusted p-values.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List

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
from tinybit.surgeon import (
    inspect_layer_scales,
    load_packed_hf_model,
    profile_activations,
    repetition_score,
)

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


def snapshot_scales(model) -> Dict[str, Dict[str, torch.Tensor]]:
    snap = {}
    for name, mod in model.named_modules():
        if isinstance(mod, LittleBitLinear):
            snap[name] = {
                "l": mod.l.data.clone(),
                "h": mod.h.data.clone(),
                "g": mod.g.data.clone(),
            }
    return snap


def restore_scales(model, snap: Dict[str, Dict[str, torch.Tensor]]) -> None:
    for name, mod in model.named_modules():
        if name in snap:
            mod.l.data.copy_(snap[name]["l"])
            mod.h.data.copy_(snap[name]["h"])
            mod.g.data.copy_(snap[name]["g"])


def run_calibrate(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    ckpt = Path(args.checkpoint)
    ckpt_sha = sha256_file(ckpt)

    model, tokenizer, n_layers = load_packed_hf_model(MODEL_ID, str(ckpt), device=str(device), dtype=dtype)
    # Calibration slice: skip 15,000 docs (disjoint from both 1k-step training AND locked test at skip=50,000)
    cal_chunks = build_fineweb_chunks(tokenizer, skip_docs=15000, num_chunks=16, seq_len=256)
    cal_res = eval_token_chunks(model, cal_chunks, device, batch_size=8)

    scale_rows = inspect_layer_scales(model)
    act_rows = profile_activations(model, cal_chunks[:1].to(device))

    prompts = [
        "The capital of France is",
        "Question: What is 12 + 15?\nAnswer:",
        "In 1969, NASA landed humans on the",
        "def fibonacci(n):\n",
    ]
    gens = []
    for p in prompts:
        ids = tokenizer(p, return_tensors="pt").input_ids.to(device)
        out = model.generate(
            ids, max_new_tokens=32, do_sample=False, use_cache=True, pad_token_id=tokenizer.eos_token_id
        )
        new_toks = out[0, ids.shape[1] :].tolist()
        gens.append(
            {
                "prompt": p,
                "output": tokenizer.decode(new_toks, skip_special_tokens=True),
                "rep3": repetition_score(new_toks, ngram=3),
            }
        )

    packet = {
        "base_checkpoint": ckpt.name,
        "base_checkpoint_sha256": ckpt_sha,
        "n_littlebit_layers": n_layers,
        "calibration_eval_tokens_sha256": cal_res["eval_tokens_sha256"],
        "calibration_ppl": cal_res["ppl"],
        "calibration_top1": cal_res["top1_acc"],
        "sample_generations": gens,
        "layer_scale_summary": scale_rows,
        "layer_activation_summary": act_rows,
    }
    out_path = Path(args.out)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(packet, f, indent=2)
    print(f"Calibration PPL (16x256): {cal_res['ppl']:.2f} | Top-1: {100*cal_res['top1_acc']:.2f}%")
    print(f"Wrote blind calibration packet to: {out_path.resolve()}")


def run_evaluate(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    ckpt = Path(args.checkpoint)
    ckpt_sha = sha256_file(ckpt)

    with open(args.patch, "r", encoding="utf-8") as f:
        agent_patch = json.load(f)

    model, tokenizer, _ = load_packed_hf_model(MODEL_ID, str(ckpt), device=str(device), dtype=dtype)
    snap = snapshot_scales(model)

    # Calibration set (for Random-Search Baseline) + Locked Held-Out Test Sets
    cal_chunks = build_fineweb_chunks(tokenizer, skip_docs=15000, num_chunks=16, seq_len=256)
    fw_test = build_fineweb_chunks(tokenizer, skip_docs=50000, num_chunks=64, seq_len=256)
    wt_test = build_wt2_chunks(tokenizer, num_chunks=64, seq_len=256)

    # 1. Measure agent patch perturbation norm ||ΔW||_F
    restore_scales(model, snap)
    agent_dw = apply_declarative_patch(model, agent_patch, expected_ckpt_sha256=ckpt_sha)
    restore_scales(model, snap)

    # 2. Construct Norm-Matched Random Layer Control (same ||ΔW||_F as agent patch)
    all_lb = [n for n, m in model.named_modules() if isinstance(m, LittleBitLinear)]
    agent_mods = {t["module"] for t in agent_patch["targets"]}
    rng = random.Random(args.seed)
    rand_pool = [n for n in all_lb if n not in agent_mods]
    rng.shuffle(rand_pool)
    mods_map = dict(model.named_modules())
    matched_mod, matched_alpha = None, 0.3
    for cand in rand_pool:
        w_norm = float(mods_map[cand].reconstruct_weight().float().norm().item())
        if w_norm >= agent_dw and w_norm > 1e-6:
            matched_mod = cand
            matched_alpha = max(0.0, 1.0 - agent_dw / w_norm)
            break
    matched_patch = {
        "experiment": "NormMatchedRandom",
        "base_checkpoint": ckpt.name,
        "base_checkpoint_sha256": ckpt_sha,
        "operation": "scale_latent_vector",
        "targets": [{"module": matched_mod, "parameter": "l"}],
        "factor": matched_alpha,
        "training_steps": 0,
        "optimizer": None,
    }

    # 3. Simple Random-Search Baseline (pick best of N=5 random edits on calibration set)
    best_rs_ppl = float("inf")
    best_rs_patch = None
    for trial in range(5):
        cand_mod = rng.choice(all_lb)
        cand_factor = rng.choice([0.3, 0.5, 0.7, 0.9, 1.1])
        p_try = {
            "experiment": f"RandomSearch_trial{trial}",
            "base_checkpoint": ckpt.name,
            "base_checkpoint_sha256": ckpt_sha,
            "operation": "scale_latent_vector",
            "targets": [{"module": cand_mod, "parameter": "l"}],
            "factor": cand_factor,
            "training_steps": 0,
            "optimizer": None,
        }
        restore_scales(model, snap)
        apply_declarative_patch(model, p_try, expected_ckpt_sha256=ckpt_sha)
        r_cal = eval_token_chunks(model, cal_chunks, device, batch_size=8)
        if r_cal["ppl"] < best_rs_ppl:
            best_rs_ppl = r_cal["ppl"]
            best_rs_patch = p_try

    def make_k_patch(idx: int, name: str) -> Dict:
        return {
            "experiment": name,
            "base_checkpoint": ckpt.name,
            "base_checkpoint_sha256": ckpt_sha,
            "operation": "scale_latent_vector",
            "targets": [{"module": f"model.layers.{idx}.self_attn.k_proj", "parameter": "l"}],
            "factor": 0.3,
            "training_steps": 0,
            "optimizer": None,
        }

    eval_list = [
        ("Baseline", None),
        ("Agent_Blind_Patch", agent_patch),
        ("Manual_K8_x0.3", make_k_patch(8, "Manual_K8_x0.3")),
        ("Manual_K15_x0.3", make_k_patch(15, "Manual_K15_x0.3")),
        ("NormMatched_Random", matched_patch),
        ("RandomSearch_Best5", best_rs_patch),
    ]

    base_fw = None
    base_wt = None
    raw_rows = []

    for name, patch in eval_list:
        restore_scales(model, snap)
        dw = apply_declarative_patch(model, patch, expected_ckpt_sha256=ckpt_sha) if patch else 0.0
        rfw = eval_token_chunks(model, fw_test, device, batch_size=8)
        rwt = eval_token_chunks(model, wt_test, device, batch_size=8)
        if base_fw is None:
            base_fw, base_wt = rfw, rwt
            fw_st = {"ci95": [0.0, 0.0], "p_raw": 1.0, "chunks_improved": 0}
            wt_st = {"ci95": [0.0, 0.0], "p_raw": 1.0, "chunks_improved": 0}
        else:
            fw_st = paired_bootstrap_stats(base_fw["items"], rfw["items"])
            wt_st = paired_bootstrap_stats(base_wt["items"], rwt["items"])
        raw_rows.append(
            {
                "name": name,
                "dw": dw,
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
            }
        )

    # Apply Holm-Bonferroni correction across the 5 non-baseline comparisons
    fw_p_adj = holm_bonferroni_adjust([r["fw_p_raw"] for r in raw_rows[1:]])
    wt_p_adj = holm_bonferroni_adjust([r["wt_p_raw"] for r in raw_rows[1:]])
    raw_rows[0]["fw_p_holm"] = 1.0
    raw_rows[0]["wt_p_holm"] = 1.0
    for i, r in enumerate(raw_rows[1:]):
        r["fw_p_holm"] = fw_p_adj[i]
        r["wt_p_holm"] = wt_p_adj[i]

    print(
        f"\nLocked Test Hashes | FW={sha256_tensor(fw_test)[:12]} | WT2={sha256_tensor(wt_test)[:12]}\n",
        flush=True,
    )
    hdr = (
        f"{'Condition':20s} | {'||dW||':>6s} | "
        f"{'FW PPL':>7s} {'dPPL':>7s} {'p_holm':>6s} {'Impr':>5s} | "
        f"{'WT2 PPL':>7s} {'dPPL':>7s} {'p_holm':>6s} {'Impr':>5s}"
    )
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)
    for r in raw_rows:
        print(
            f"{r['name']:20s} | {r['dw']:6.2f} | "
            f"{r['fw_ppl']:7.2f} {r['fw_dppl']:+7.2f} {r['fw_p_holm']:6.3f} {r['fw_impr']:2d}/64 | "
            f"{r['wt_ppl']:7.2f} {r['wt_dppl']:+7.2f} {r['wt_p_holm']:6.3f} {r['wt_impr']:2d}/64",
            flush=True,
        )

    out_path = Path(args.out)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "checkpoint": str(ckpt),
                "checkpoint_sha256": ckpt_sha,
                "fw_test_sha256": sha256_tensor(fw_test),
                "wt_test_sha256": sha256_tensor(wt_test),
                "agent_patch": agent_patch,
                "matched_random_patch": matched_patch,
                "random_search_best_patch": best_rs_patch,
                "results": raw_rows,
            },
            f,
            indent=2,
        )
    print(f"\nSaved Experiment E locked audit results to: {out_path.resolve()}", flush=True)


def main():
    p = argparse.ArgumentParser(description="Experiment E: Blind Weight-Space Repair Harness")
    p.add_argument("--mode", choices=["calibrate", "evaluate"], required=True)
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--patch", type=str, default=None, help="Path to frozen declarative JSON patch (evaluate mode)")
    p.add_argument("--out", type=str, default="experiment_e_output.json")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    if args.mode == "calibrate":
        run_calibrate(args)
    else:
        if not args.patch:
            raise ValueError("--patch is required in --mode evaluate")
        run_evaluate(args)


if __name__ == "__main__":
    main()
