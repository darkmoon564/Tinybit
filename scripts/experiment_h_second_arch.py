"""Experiment H: Second-Architecture Replication (SmolLM2-360M + SmolLM2-1.7B Teacher)
and Qwen2.5-0.5B Dense Pure-Temperature (Weight+Bias vs. Weight-Only) Control.

Closes the major external-validity & mechanism critiques in ~50 min on Kaggle T4 x2:
  Part 1 (~3 min): Qwen2.5-0.5B Dense FP16 control comparing weight-only K8 x0.3 vs.
    pure-temperature (weight+bias) K8 x0.3 on locked 16K FineWeb & WT2.
  Part 2 (~5 min): SmolLM2-360M (Llama architecture, 32 blocks, no Q/K biases) @ 1.0 BPW
    Dense FP16 vs. Vanilla LittleBit-2 (PTQ) vs. Hessian-LittleBit-2 + ARB-X (PTQ).
  Part 3 (~35 min): 500-step FineWeb-Edu QAT + SmolLM2-1.7B teacher distillation on
    SmolLM2-360M (1.0 BPW, Vanilla LittleBit-2), saved to disk.
  Part 4 (~8 min): Locked held-out audit (12 unseen prompts + 16K FineWeb + 16K WT2)
    comparing Contrastive Subspace (Best-of-5) vs. 5-seed Random Layer & Random Subspace
    on SmolLM2-360M (1.0 BPW).
"""

from __future__ import annotations

import copy
import gc
import json
import os
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Dict, List

import torch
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
)
from tinybit.eval_protocol import (
    apply_declarative_patch,
    eval_token_chunks,
    sha256_file,
    sha256_tensor,
)
from tinybit.hessian_repair import convert_model_hessian_littlebit2
from scripts.experiment_f_subspace_loop_surgery import (
    CAL_PROMPTS,
    TEST_PROMPTS,
    build_fineweb_chunks,
    build_wt2_chunks,
    contrastive_loop_latent_attribution,
    eval_prompts,
    make_subspace_patch,
    restore_l,
    snapshot_l,
)
from scripts.train_fineweb_1000 import fineweb_batch_stream

QWEN_ID = "Qwen/Qwen2.5-0.5B"
SMOL_STUDENT_ID = "HuggingFaceTB/SmolLM2-360M"
SMOL_TEACHER_ID = "HuggingFaceTB/SmolLM2-1.7B"
OUT_JSON = Path("exp_h_second_arch_report.json")


def run_part1_qwen_pure_temp_control(device: torch.device, dtype: torch.dtype) -> Dict:
    print("\n================ PART 1: Qwen2.5-0.5B Dense Pure-Temp Control ================", flush=True)
    tok = AutoTokenizer.from_pretrained(QWEN_ID)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    fw = build_fineweb_chunks(tok, skip_docs=50000, num_chunks=64, seq_len=256)
    wt = build_wt2_chunks(tok, num_chunks=64, seq_len=256)

    model = AutoModelForCausalLM.from_pretrained(QWEN_ID, dtype=dtype).to(device)
    model.eval()

    k8 = model.model.layers[8].self_attn.k_proj
    orig_w = k8.weight.data.clone()
    orig_b = k8.bias.data.clone() if k8.bias is not None else None

    b_fw = eval_token_chunks(model, fw, device)["ppl"]
    b_wt = eval_token_chunks(model, wt, device)["ppl"]

    # 1a. Weight-only K8 x 0.3
    k8.weight.data.mul_(0.3)
    wo_fw = eval_token_chunks(model, fw, device)["ppl"]
    wo_wt = eval_token_chunks(model, wt, device)["ppl"]

    # 1b. Pure-temperature (Weight + Bias) K8 x 0.3
    k8.weight.data.copy_(orig_w).mul_(0.3)
    if orig_b is not None:
        k8.bias.data.copy_(orig_b).mul_(0.3)
    wb_fw = eval_token_chunks(model, fw, device)["ppl"]
    wb_wt = eval_token_chunks(model, wt, device)["ppl"]

    print(f"  Dense Baseline          | FW={b_fw:.2f} | WT2={b_wt:.2f}", flush=True)
    print(f"  K8 Weight-Only x0.3     | FW={wo_fw:.2f} ({wo_fw-b_fw:+.2f}) | WT2={wo_wt:.2f} ({wo_wt-b_wt:+.2f})", flush=True)
    print(f"  K8 Pure-Temp (W+B) x0.3 | FW={wb_fw:.2f} ({wb_fw-b_fw:+.2f}) | WT2={wb_wt:.2f} ({wb_wt-b_wt:+.2f})", flush=True)

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "baseline_fw": b_fw,
        "baseline_wt": b_wt,
        "weight_only_fw_dppl": wo_fw - b_fw,
        "weight_only_wt_dppl": wo_wt - b_wt,
        "pure_temp_wb_fw_dppl": wb_fw - b_fw,
        "pure_temp_wb_wt_dppl": wb_wt - b_wt,
    }


def main():
    n_gpus = torch.cuda.device_count()
    dev = torch.device("cuda:0" if n_gpus >= 1 else "cpu")
    teacher_gpu = 1 if n_gpus >= 2 else 0
    cc_major = torch.cuda.get_device_capability(0)[0] if n_gpus >= 1 else 0
    dtype = torch.bfloat16 if cc_major >= 8 else torch.float16

    report = {"device": str(dev), "n_gpus": n_gpus}

    # --- PART 1: Qwen2.5-0.5B Dense Pure-Temp Control ---
    report["part1_qwen_pure_temp"] = run_part1_qwen_pure_temp_control(dev, dtype)

    # --- PART 2: SmolLM2-360M PTQ Comparison (Dense vs Vanilla LB2 vs Hessian-LB2 + ARB-X) ---
    print("\n================ PART 2: SmolLM2-360M @ 1.0 BPW PTQ Comparison ================", flush=True)
    tok = AutoTokenizer.from_pretrained(SMOL_STUDENT_ID)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    cal_ptq = build_fineweb_chunks(tok, skip_docs=0, num_chunks=32, seq_len=256)
    cal_audit = build_fineweb_chunks(tok, skip_docs=15000, num_chunks=16, seq_len=256)
    fw_test = build_fineweb_chunks(tok, skip_docs=50000, num_chunks=64, seq_len=256)
    wt_test = build_wt2_chunks(tok, num_chunks=64, seq_len=256)

    dense_smol = AutoModelForCausalLM.from_pretrained(SMOL_STUDENT_ID, dtype=dtype).to(dev)
    dense_smol.eval()
    d_fw = eval_token_chunks(dense_smol, fw_test, dev)
    d_wt = eval_token_chunks(dense_smol, wt_test, dev)
    print(f"  [SmolLM2-360M Dense FP16]   FW={d_fw['ppl']:.2f} ({100*d_fw['top1_acc']:.2f}%) | WT2={d_wt['ppl']:.2f}", flush=True)

    # Vanilla LittleBit-2 (1.0 BPW)
    m_van = copy.deepcopy(dense_smol)
    rep_van = convert_model_to_littlebit(m_van, target_bpw=1.0, use_itq=True, itq_iters=30)
    print(rep_van.summary(), flush=True)
    v_fw = eval_token_chunks(m_van, fw_test, dev)
    v_wt = eval_token_chunks(m_van, wt_test, dev)
    print(f"  [SmolLM2 Vanilla LB2 PTQ]   FW={v_fw['ppl']:.2f} | WT2={v_wt['ppl']:.2f}", flush=True)

    # Hessian-LittleBit-2 + ARB-X (1.0 BPW, zero backprop)
    m_hes = dense_smol
    convert_model_hessian_littlebit2(
        m_hes, cal_chunks=cal_ptq, target_bpw=1.0, use_itq=True, itq_iters=30, arb_iters=5, flip_u_signs=True, batch_size=4, verbose=False
    )
    h_fw = eval_token_chunks(m_hes, fw_test, dev)
    h_wt = eval_token_chunks(m_hes, wt_test, dev)
    print(f"  [SmolLM2 Hessian+ARB-X PTQ] FW={h_fw['ppl']:.2f} | WT2={h_wt['ppl']:.2f}", flush=True)
    del m_hes
    gc.collect()
    torch.cuda.empty_cache()

    report["part2_smollm2_ptq"] = {
        "dense_fw_ppl": d_fw["ppl"],
        "dense_wt2_ppl": d_wt["ppl"],
        "vanilla_lb2_fw_ppl": v_fw["ppl"],
        "vanilla_lb2_wt2_ppl": v_wt["ppl"],
        "hessian_arbx_fw_ppl": h_fw["ppl"],
        "hessian_arbx_wt2_ppl": h_wt["ppl"],
        "ptq_fw_improvement_x": v_fw["ppl"] / max(h_fw["ppl"], 1e-6),
    }

    # --- PART 3: 500-Step FineWeb-Edu QAT + SmolLM2-1.7B Teacher Distillation ---
    print("\n================ PART 3: SmolLM2-360M 500-Step FineWeb QAT + 1.7B Teacher ================", flush=True)
    student = m_van.float()
    student.gradient_checkpointing_enable()
    student.config.use_cache = False

    teacher = AutoModelForCausalLM.from_pretrained(SMOL_TEACHER_ID, dtype=dtype, device_map={"": teacher_gpu})
    teacher.eval()
    print(f"Loaded frozen teacher {SMOL_TEACHER_ID} on cuda:{teacher_gpu}", flush=True)

    bs = 2 if n_gpus >= 2 else 1
    accum = 8 if n_gpus >= 2 else 16
    t_q = time.time()
    trainer = QATDistillationTrainer(
        student=student,
        teacher=teacher,
        config=DistillationConfig(
            lr_latent=2e-4,
            lr_scale=1e-3,
            lr_other=5e-5,
            temperature=2.0,
            kl_alpha=0.7,
            grad_accum_steps=accum,
            max_steps=500,
            warmup_steps=30,
            log_every=50,
            use_amp=(cc_major >= 8),
            amp_dtype=torch.bfloat16,
        ),
        device=dev,
    )
    trainer.train(fineweb_batch_stream(tok, seq_len=256, batch_size=bs))
    print(f"Finished 500 QAT steps in {(time.time() - t_q) / 60:.1f} min", flush=True)

    del teacher, trainer
    gc.collect()
    torch.cuda.empty_cache()

    student.gradient_checkpointing_disable()
    student.config.use_cache = True
    pack_model(student, scale_dtype=torch.float16)
    for mod in student.modules():
        if not isinstance(mod, LittleBitLinear):
            for p in mod.parameters(recurse=False):
                if p.is_floating_point():
                    p.data = p.data.half()

    ckpt_path = Path("smollm2-360m-littlebit2-1.0bpw-fineweb-500steps.pt")
    torch.save(student.state_dict(), ckpt_path)
    ckpt_sha = sha256_file(ckpt_path)
    mem = model_memory_report(student)
    print(f"Saved {ckpt_path} ({os.path.getsize(ckpt_path)/(1024**2):.2f} MiB) | {mem}", flush=True)

    # --- PART 4: Contrastive Subspace vs 5-Seed Random Search Audit on SmolLM2-360M ---
    print("\n================ PART 4: SmolLM2-360M Contrastive vs 5-Seed Random Audit ================", flush=True)
    snap = snapshot_l(student)
    base_cal_ppl = eval_token_chunks(student, cal_audit, dev)["ppl"]
    base_fw = eval_token_chunks(student, fw_test, dev)
    base_wt = eval_token_chunks(student, wt_test, dev)
    base_gen = eval_prompts(student, tok, TEST_PROMPTS, dev)
    print(
        f"SmolLM2 1.0-BPW Baseline | FW={base_fw['ppl']:.2f} ({100*base_fw['top1_acc']:.2f}%) | "
        f"WT2={base_wt['ppl']:.2f} | Unseen Rep3={base_gen['avg_rep3']:.3f}",
        flush=True,
    )

    def cal_obj(rep3, cppl):
        pen = max(0.0, cppl - base_cal_ppl) * 0.05 + (10.0 if cppl > base_cal_ppl + 4.0 else 0.0)
        return rep3 + pen

    # Contrastive Subspace (Best-of-5)
    scores = contrastive_loop_latent_attribution(student, tok, CAL_PROMPTS, dev)
    sub_trials = [(15, 0.0), (40, 0.0), (80, 0.0), (80, 0.3), (150, 0.5)]
    best_c_obj, best_c_patch = float("inf"), None
    for K, fac in sub_trials:
        restore_l(student, snap)
        p_c = make_subspace_patch(f"Con_K{K}_x{fac}", ckpt_path.name, ckpt_sha, scores[:K], fac, "Contrastive")
        apply_declarative_patch(student, p_c, expected_ckpt_sha256=ckpt_sha)
        o = cal_obj(eval_prompts(student, tok, CAL_PROMPTS, dev)["avg_rep3"], eval_token_chunks(student, cal_audit, dev)["ppl"])
        if o < best_c_obj:
            best_c_obj, best_c_patch = o, p_c

    restore_l(student, snap)
    apply_declarative_patch(student, best_c_patch, expected_ckpt_sha256=ckpt_sha)
    c_fw = eval_token_chunks(student, fw_test, dev)["ppl"] - base_fw["ppl"]
    c_wt = eval_token_chunks(student, wt_test, dev)["ppl"] - base_wt["ppl"]
    c_rep = eval_prompts(student, tok, TEST_PROMPTS, dev)["avg_rep3"]
    print(f"  Contrastive Best-of-5 ({best_c_patch['experiment']}) | Rep3={c_rep:.3f} | FW={c_fw:+.2f} | WT2={c_wt:+.2f}", flush=True)

    # 5-Seed Random Layer & Random Subspace
    all_lb = [n for n, m in student.named_modules() if isinstance(m, LittleBitLinear)]
    rl_runs, rs_runs = [], []
    for seed in range(1, 6):
        rng = random.Random(2000 + seed)
        # RandLayer Best-of-5
        bo, bp = float("inf"), None
        for i in range(5):
            restore_l(student, snap)
            pt = {
                "experiment": f"RL_s{seed}_{i}",
                "base_checkpoint": ckpt_path.name,
                "base_checkpoint_sha256": ckpt_sha,
                "operation": "scale_latent_vector",
                "targets": [{"module": rng.choice(all_lb), "parameter": "l"}],
                "factor": rng.choice([0.5, 0.7, 0.85, 0.9, 1.1]),
                "training_steps": 0,
                "optimizer": None,
            }
            apply_declarative_patch(student, pt, expected_ckpt_sha256=ckpt_sha)
            o = cal_obj(eval_prompts(student, tok, CAL_PROMPTS, dev)["avg_rep3"], eval_token_chunks(student, cal_audit, dev)["ppl"])
            if o < bo:
                bo, bp = o, pt
        restore_l(student, snap)
        apply_declarative_patch(student, bp, expected_ckpt_sha256=ckpt_sha)
        rl_runs.append({
            "seed": seed,
            "rep3": eval_prompts(student, tok, TEST_PROMPTS, dev)["avg_rep3"],
            "fw_dppl": eval_token_chunks(student, fw_test, dev)["ppl"] - base_fw["ppl"],
            "wt_dppl": eval_token_chunks(student, wt_test, dev)["ppl"] - base_wt["ppl"],
        })

        # RandSubspace Best-of-5
        bo_s, bp_s = float("inf"), None
        for K, fac in sub_trials:
            restore_l(student, snap)
            pt = make_subspace_patch(f"RS_s{seed}_K{K}", ckpt_path.name, ckpt_sha, rng.sample(scores, K), fac, "Random")
            apply_declarative_patch(student, pt, expected_ckpt_sha256=ckpt_sha)
            o = cal_obj(eval_prompts(student, tok, CAL_PROMPTS, dev)["avg_rep3"], eval_token_chunks(student, cal_audit, dev)["ppl"])
            if o < bo_s:
                bo_s, bp_s = o, pt
        restore_l(student, snap)
        apply_declarative_patch(student, bp_s, expected_ckpt_sha256=ckpt_sha)
        rs_runs.append({
            "seed": seed,
            "rep3": eval_prompts(student, tok, TEST_PROMPTS, dev)["avg_rep3"],
            "fw_dppl": eval_token_chunks(student, fw_test, dev)["ppl"] - base_fw["ppl"],
            "wt_dppl": eval_token_chunks(student, wt_test, dev)["ppl"] - base_wt["ppl"],
        })
        print(
            f"  [Seed {seed}/5] RandLayer: Rep3={rl_runs[-1]['rep3']:.3f} FW={rl_runs[-1]['fw_dppl']:+.2f} WT2={rl_runs[-1]['wt_dppl']:+.2f} | "
            f"RandSubsp: Rep3={rs_runs[-1]['rep3']:.3f} FW={rs_runs[-1]['fw_dppl']:+.2f} WT2={rs_runs[-1]['wt_dppl']:+.2f}",
            flush=True,
        )

    restore_l(student, snap)
    report["part3_and_4_smollm2_audit"] = {
        "checkpoint": str(ckpt_path),
        "checkpoint_sha256": ckpt_sha,
        "memory_mib": mem,
        "baseline_fw_ppl": base_fw["ppl"],
        "baseline_fw_top1": base_fw["top1_acc"],
        "baseline_wt2_ppl": base_wt["ppl"],
        "baseline_rep3": base_gen["avg_rep3"],
        "contrastive": {"patch": best_c_patch["experiment"], "rep3": c_rep, "fw_dppl": c_fw, "wt_dppl": c_wt},
        "random_layer_5seeds": rl_runs,
        "random_subspace_5seeds": rs_runs,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved full Experiment H report to {OUT_JSON.resolve()}", flush=True)


if __name__ == "__main__":
    main()
