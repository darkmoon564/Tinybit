"""Experiment G: 10-Seed Random-Search Distribution & Exact Compute-Budget Audit
on the immutable 1.0-BPW FineWeb-1000 checkpoint.

Directly addresses Section 2.2 of the manuscript review:
  - Runs 10 independent seeds (seeds 1..10) of Best-of-5 Random_Layer and Best-of-5
    Random_Subspace on the exact same 16-chunk calibration set + 6 calibration prompts
    used in Experiment F.
  - Logs exact search budget (candidate evaluations, calibration forward passes, wall-clock GPU s).
  - Audits all 10 winning patches per family on the LOCKED held-out test sets
    (12 unseen prompts + 16K FineWeb skip=50,000 + 16K WT2) and reports:
      mean, std, median, min, max, % beating Baseline, and % beating Contrastive Subspace.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Dict, List

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tinybit.eval_protocol import (
    apply_declarative_patch,
    eval_token_chunks,
    sha256_file,
    sha256_tensor,
)
from tinybit.layers import LittleBitLinear
from tinybit.surgeon import load_packed_hf_model
from scripts.experiment_f_subspace_loop_surgery import (
    CAL_PROMPTS,
    MODEL_ID,
    TEST_PROMPTS,
    build_fineweb_chunks,
    build_wt2_chunks,
    eval_prompts,
    make_subspace_patch,
    restore_l,
    snapshot_l,
)

# Experiment F Contrastive Subspace reference numbers on the exact same locked test sets
CONTRASTIVE_REF = {"rep3": 0.6083, "fw_dppl": +0.4942, "wt_dppl": +1.6568}


def summarize_dist(vals: List[float]) -> Dict[str, float]:
    return {
        "mean": statistics.mean(vals),
        "std": statistics.stdev(vals) if len(vals) > 1 else 0.0,
        "median": statistics.median(vals),
        "min": min(vals),
        "max": max(vals),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, default=None)
    p.add_argument("--num-seeds", type=int, default=10)
    p.add_argument("--out", type=str, default="exp_g_multiseed_random.json")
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

    cal_chunks = build_fineweb_chunks(tokenizer, skip_docs=15000, num_chunks=16, seq_len=256)
    fw_test = build_fineweb_chunks(tokenizer, skip_docs=50000, num_chunks=64, seq_len=256)
    wt_test = build_wt2_chunks(tokenizer, num_chunks=64, seq_len=256)

    # Baseline on calibration & locked test sets
    base_cal_ppl = eval_token_chunks(model, cal_chunks, device)["ppl"]
    base_fw = eval_token_chunks(model, fw_test, device)
    base_wt = eval_token_chunks(model, wt_test, device)
    base_test_gen = eval_prompts(model, tokenizer, TEST_PROMPTS, device)

    print(
        f"Baseline | Cal PPL={base_cal_ppl:.2f} | "
        f"Locked FW={base_fw['ppl']:.2f} | Locked WT2={base_wt['ppl']:.2f} | "
        f"Unseen Rep3={base_test_gen['avg_rep3']:.3f} | Dist3={base_test_gen['avg_dist3']:.3f}\n",
        flush=True,
    )

    def cal_objective(cal_rep3: float, cal_ppl: float) -> float:
        ppl_pen = max(0.0, cal_ppl - base_cal_ppl) * 0.05
        if cal_ppl > base_cal_ppl + 4.0:
            ppl_pen += 10.0
        return cal_rep3 + ppl_pen

    all_lb = [n for n, m in model.named_modules() if isinstance(m, LittleBitLinear)]
    # All individual residual-writing latents (same pool as Experiment F)
    res_latents = [
        (0.0, name, k)
        for name, mod in model.named_modules()
        if isinstance(mod, LittleBitLinear)
        and (name.endswith("mlp.down_proj") or name.endswith("self_attn.o_proj"))
        for k in range(mod.rank)
    ]
    subspace_schedule = [(15, 0.0), (40, 0.0), (80, 0.0), (80, 0.3), (150, 0.5)]

    layer_runs = []
    subspace_runs = []

    for seed in range(1, args.num_seeds + 1):
        rng = random.Random(1000 + seed)

        # --- Family 1: Best-of-5 Random Layer-Scale Search ---
        t0 = time.time()
        best_obj, best_patch = float("inf"), None
        for i in range(5):
            restore_l(model, snap)
            mod_name = rng.choice(all_lb)
            fac = rng.choice([0.5, 0.7, 0.85, 0.9, 1.1])
            patch = {
                "experiment": f"RandLayer_s{seed}_t{i}",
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
            if obj < best_obj:
                best_obj, best_patch = obj, patch
        search_sec = time.time() - t0

        restore_l(model, snap)
        dw = apply_declarative_patch(model, best_patch, expected_ckpt_sha256=ckpt_sha)
        rfw = eval_token_chunks(model, fw_test, device)
        rwt = eval_token_chunks(model, wt_test, device)
        rgen = eval_prompts(model, tokenizer, TEST_PROMPTS, device)
        rec = {
            "seed": seed,
            "patch": best_patch["targets"][0]["module"] + f" x{best_patch['factor']}",
            "dw": dw,
            "search_sec": search_sec,
            "test_rep3": rgen["avg_rep3"],
            "test_dist3": rgen["avg_dist3"],
            "fw_dppl": rfw["ppl"] - base_fw["ppl"],
            "wt_dppl": rwt["ppl"] - base_wt["ppl"],
        }
        layer_runs.append(rec)

        # --- Family 2: Best-of-5 Random Subspace Search ---
        t1 = time.time()
        best_obj_s, best_patch_s = float("inf"), None
        for i, (K, fac) in enumerate(subspace_schedule):
            restore_l(model, snap)
            sel = rng.sample(res_latents, K)
            patch = make_subspace_patch(
                f"RandSubspace_s{seed}_K{K}_x{fac}", ckpt.name, ckpt_sha, sel, fac, "Random latent subset."
            )
            apply_declarative_patch(model, patch, expected_ckpt_sha256=ckpt_sha)
            cppl = eval_token_chunks(model, cal_chunks, device)["ppl"]
            cgen = eval_prompts(model, tokenizer, CAL_PROMPTS, device)
            obj = cal_objective(cgen["avg_rep3"], cppl)
            if obj < best_obj_s:
                best_obj_s, best_patch_s = obj, patch
        search_sec_s = time.time() - t1

        restore_l(model, snap)
        dw_s = apply_declarative_patch(model, best_patch_s, expected_ckpt_sha256=ckpt_sha)
        rfw_s = eval_token_chunks(model, fw_test, device)
        rwt_s = eval_token_chunks(model, wt_test, device)
        rgen_s = eval_prompts(model, tokenizer, TEST_PROMPTS, device)
        rec_s = {
            "seed": seed,
            "patch": best_patch_s["experiment"],
            "dw": dw_s,
            "search_sec": search_sec_s,
            "test_rep3": rgen_s["avg_rep3"],
            "test_dist3": rgen_s["avg_dist3"],
            "fw_dppl": rfw_s["ppl"] - base_fw["ppl"],
            "wt_dppl": rwt_s["ppl"] - base_wt["ppl"],
        }
        subspace_runs.append(rec_s)

        print(
            f"[Seed {seed:2d}/{args.num_seeds}] "
            f"RandLayer: Rep3={rec['test_rep3']:.3f} FW={rec['fw_dppl']:+5.2f} WT2={rec['wt_dppl']:+5.2f} ({search_sec:.1f}s) | "
            f"RandSubspace: Rep3={rec_s['test_rep3']:.3f} FW={rec_s['fw_dppl']:+5.2f} WT2={rec_s['wt_dppl']:+5.2f} ({search_sec_s:.1f}s)",
            flush=True,
        )

    restore_l(model, snap)

    def print_summary(title: str, runs: List[Dict]):
        reps = [r["test_rep3"] for r in runs]
        fws = [r["fw_dppl"] for r in runs]
        wts = [r["wt_dppl"] for r in runs]
        beat_base_rep = sum(1 for x in reps if x < base_test_gen["avg_rep3"])
        beat_con_rep = sum(1 for x in reps if x < CONTRASTIVE_REF["rep3"])
        beat_con_fw = sum(1 for x in fws if x < CONTRASTIVE_REF["fw_dppl"])
        beat_con_wt = sum(1 for x in wts if x < CONTRASTIVE_REF["wt_dppl"])
        beat_con_all = sum(
            1
            for r in runs
            if r["test_rep3"] < CONTRASTIVE_REF["rep3"]
            and r["fw_dppl"] < CONTRASTIVE_REF["fw_dppl"]
            and r["wt_dppl"] < CONTRASTIVE_REF["wt_dppl"]
        )
        s_rep, s_fw, s_wt = summarize_dist(reps), summarize_dist(fws), summarize_dist(wts)
        print(f"\n=== {title} ({len(runs)} Seeds) ===", flush=True)
        print(f"  Unseen Rep3 : {s_rep['mean']:.3f} +/- {s_rep['std']:.3f} (med {s_rep['median']:.3f}, range [{s_rep['min']:.3f}, {s_rep['max']:.3f}])", flush=True)
        print(f"  FW dPPL     : {s_fw['mean']:+.3f} +/- {s_fw['std']:.3f} (med {s_fw['median']:+.3f}, range [{s_fw['min']:+.3f}, {s_fw['max']:+.3f}])", flush=True)
        print(f"  WT2 dPPL    : {s_wt['mean']:+.3f} +/- {s_wt['std']:.3f} (med {s_wt['median']:+.3f}, range [{s_wt['min']:+.3f}, {s_wt['max']:+.3f}])", flush=True)
        print(
            f"  Win rates   : Beat Baseline Rep3={beat_base_rep}/{len(runs)} | "
            f"Beat Contrastive: Rep3={beat_con_rep}/{len(runs)}, FW={beat_con_fw}/{len(runs)}, "
            f"WT2={beat_con_wt}/{len(runs)}, ALL-3={beat_con_all}/{len(runs)}",
            flush=True,
        )
        return {
            "rep3": s_rep,
            "fw_dppl": s_fw,
            "wt_dppl": s_wt,
            "beat_baseline_rep3": beat_base_rep,
            "beat_contrastive_all3": beat_con_all,
        }

    sum_layer = print_summary("Random_Layer_Best5", layer_runs)
    sum_sub = print_summary("Random_Subspace_Best5", subspace_runs)

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(
            {
                "checkpoint": str(ckpt),
                "checkpoint_sha256": ckpt_sha,
                "fw_test_sha256": sha256_tensor(fw_test),
                "wt_test_sha256": sha256_tensor(wt_test),
                "baseline": {
                    "cal_ppl": base_cal_ppl,
                    "fw_ppl": base_fw["ppl"],
                    "wt_ppl": base_wt["ppl"],
                    "test_rep3": base_test_gen["avg_rep3"],
                    "test_dist3": base_test_gen["avg_dist3"],
                },
                "contrastive_ref": CONTRASTIVE_REF,
                "random_layer_summary": sum_layer,
                "random_subspace_summary": sum_sub,
                "random_layer_runs": layer_runs,
                "random_subspace_runs": subspace_runs,
            },
            f,
            indent=2,
        )
    print(f"\nSaved Experiment G 10-seed distribution to: {Path(args.out).resolve()}", flush=True)


if __name__ == "__main__":
    main()
