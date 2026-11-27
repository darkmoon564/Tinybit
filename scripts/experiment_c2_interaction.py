"""Experiment C2: Layer 1 vs Layer 8 interaction, dose-response fine sweep,
genuinely norm-matched controls (layers 2 & 3), and paired bootstrap 95% CIs.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tinybit.layers import LittleBitLinear
from tinybit.surgeon import load_packed_hf_model
from scripts.experiment_c_controls import EVAL_DOMAINS

CHECKPOINT = ROOT / "checkpoints" / "qwen2.5-0.5b-littlebit2-0.5bpw.pt"
RESULTS_OUT = ROOT / "results" / "experiment_c2_results.json"
PATCHES_DIR = ROOT / "patches"
MODEL_ID = "Qwen/Qwen2.5-0.5B"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@torch.no_grad()
def evaluate_per_passage(
    model,
    domain_batches: Dict[str, Tuple[torch.Tensor, torch.Tensor]],
) -> Dict:
    """Compute exact token-weighted PPL, Top-1 Acc, and per-passage stats for bootstrapping."""
    total_nll = 0.0
    total_tokens = 0
    total_correct = 0
    domain_ppls: Dict[str, float] = {}
    domain_accs: Dict[str, float] = {}
    passages: List[Dict] = []

    for domain, (input_ids, attention_mask) in domain_batches.items():
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits.float()
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = input_ids[:, 1:].contiguous()
        shift_mask = attention_mask[:, 1:].contiguous().bool()

        B, T, V = shift_logits.shape
        dom_nll = 0.0
        dom_tok = 0
        dom_cor = 0

        for b in range(B):
            m = shift_mask[b]
            fl = shift_logits[b][m]
            fy = shift_labels[b][m]
            p_nll = F.cross_entropy(fl, fy, reduction="sum").item()
            p_tok = int(fy.numel())
            p_cor = int((fl.argmax(dim=-1) == fy).sum().item())
            passages.append(
                {
                    "domain": domain,
                    "idx": b,
                    "nll_sum": p_nll,
                    "n_tokens": p_tok,
                    "n_correct": p_cor,
                    "ppl": math.exp(p_nll / max(p_tok, 1)),
                }
            )
            dom_nll += p_nll
            dom_tok += p_tok
            dom_cor += p_cor

        domain_ppls[domain] = math.exp(dom_nll / max(dom_tok, 1))
        domain_accs[domain] = dom_cor / max(dom_tok, 1)
        total_nll += dom_nll
        total_tokens += dom_tok
        total_correct += dom_cor

    return {
        "ppl": math.exp(total_nll / max(total_tokens, 1)),
        "top1_acc": total_correct / max(total_tokens, 1),
        "n_tokens": total_tokens,
        "domain_ppl": domain_ppls,
        "domain_acc": domain_accs,
        "passages": passages,
    }


def paired_bootstrap_ci(
    base_passages: List[Dict],
    edit_passages: List[Dict],
    n_boot: int = 1000,
    seed: int = 42,
) -> Tuple[float, float, int]:
    """Paired bootstrap 95% CI for delta_PPL = PPL(edit) - PPL(base) across passages."""
    rng = random.Random(seed)
    n = len(base_passages)
    deltas = []
    for _ in range(n_boot):
        idxs = [rng.randrange(n) for _ in range(n)]
        b_nll = sum(base_passages[i]["nll_sum"] for i in idxs)
        e_nll = sum(edit_passages[i]["nll_sum"] for i in idxs)
        toks = sum(base_passages[i]["n_tokens"] for i in idxs)
        deltas.append(math.exp(e_nll / toks) - math.exp(b_nll / toks))
    deltas.sort()
    lo = deltas[int(0.025 * n_boot)]
    hi = deltas[int(0.975 * n_boot)]
    improved = sum(
        1 for b, e in zip(base_passages, edit_passages) if e["ppl"] < b["ppl"]
    )
    return lo, hi, improved


def main():
    t0 = time.time()
    print(f"Loading immutable packed checkpoint: {CHECKPOINT}", flush=True)
    model, tokenizer, n_layers = load_packed_hf_model(
        MODEL_ID, str(CHECKPOINT), device="cpu", dtype=torch.float32
    )
    print(f"Loaded {n_layers} packed linear projections in {time.time() - t0:.1f}s\n", flush=True)

    tokenizer.padding_side = "right"
    domain_batches: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    for domain, texts in EVAL_DOMAINS.items():
        enc = tokenizer(texts, return_tensors="pt", padding=True)
        domain_batches[domain] = (enc["input_ids"], enc["attention_mask"])

    k_layers: Dict[int, LittleBitLinear] = {}
    orig_k_l: Dict[int, torch.Tensor] = {}
    for idx in range(24):
        mod = dict(model.named_modules())[f"model.layers.{idx}.self_attn.k_proj"]
        assert isinstance(mod, LittleBitLinear)
        k_layers[idx] = mod
        orig_k_l[idx] = mod.l.data.clone()

    def restore():
        for idx, mod in k_layers.items():
            mod.l.data.copy_(orig_k_l[idx])

    ckpt_sha256 = sha256_file(CHECKPOINT)

    experiments = [
        ("Baseline", [], 1.0),
        ("C2.1_k1_x0.3", [1], 0.3),
        ("C2.2_k8_x0.3", [8], 0.3),
        ("C2.3_k18_x0.3", [1, 8], 0.3),
        ("C2.4_k18_x0.1", [1, 8], 0.1),
        ("C2.5_k18_x0.5", [1, 8], 0.5),
        ("C2.6_k018_x0.5", [0, 1, 8], 0.5),
        ("C2.7_k018_x0.4", [0, 1, 8], 0.4),
        ("C2.8_norm_matched_k23_x0.3", [2, 3], 0.3),
        ("C2.9_norm_matched_k2_x0.3", [2], 0.3),
    ]

    header = (
        f"{'Experiment':28s} | {'PPL':>7s} | {'dPPL':>7s} | "
        f"{'95% Boot CI':>17s} | {'Impr':>5s} | {'Top1%':>6s} | "
        f"{'Sci':>6s} {'Gen':>6s} {'Math':>6s} {'Code':>6s}"
    )
    print(header, flush=True)
    print("-" * len(header), flush=True)

    PATCHES_DIR.mkdir(parents=True, exist_ok=True)
    base_res = None
    results = []

    for exp_name, layer_indices, scale in experiments:
        restore()
        for idx in layer_indices:
            k_layers[idx].l.data *= scale

        res = evaluate_per_passage(model, domain_batches)
        if base_res is None:
            base_res = res
            ci_lo, ci_hi, improved = 0.0, 0.0, 0
        else:
            ci_lo, ci_hi, improved = paired_bootstrap_ci(
                base_res["passages"], res["passages"], n_boot=1000, seed=42
            )

        dppl = res["ppl"] - base_res["ppl"]
        dp = res["domain_ppl"]
        ci_str = f"[{ci_lo:+6.1f}, {ci_hi:+6.1f}]" if layer_indices else "        —        "
        impr_str = f"{improved:2d}/24" if layer_indices else "  —  "
        print(
            f"{exp_name:28s} | {res['ppl']:7.2f} | {dppl:+7.2f} | "
            f"{ci_str:>17s} | {impr_str:>5s} | {100.0 * res['top1_acc']:5.2f}% | "
            f"{dp['science']:6.1f} {dp['general']:6.1f} {dp['math']:6.1f} {dp['code']:6.1f}",
            flush=True,
        )

        if layer_indices:
            patch_spec = {
                "experiment": exp_name,
                "base_checkpoint": CHECKPOINT.name,
                "base_checkpoint_sha256": ckpt_sha256,
                "operation": "scale_latent_vector",
                "targets": [
                    {"module": f"model.layers.{idx}.self_attn.k_proj", "parameter": "l"}
                    for idx in layer_indices
                ],
                "factor": scale,
                "training_steps": 0,
                "optimizer": None,
            }
            with open(PATCHES_DIR / f"{exp_name}.json", "w", encoding="utf-8") as pf:
                json.dump(patch_spec, pf, indent=2)

        results.append(
            {
                "name": exp_name,
                "k_proj_layers": layer_indices,
                "scale": scale,
                "ppl": res["ppl"],
                "delta_ppl": dppl,
                "boot_ci_95": [ci_lo, ci_hi],
                "passages_improved": improved,
                "total_passages": len(res["passages"]),
                "top1_acc": res["top1_acc"],
                "delta_top1_acc": res["top1_acc"] - base_res["top1_acc"],
                "domain_ppl": dp,
                "domain_acc": res["domain_acc"],
            }
        )

    restore()
    RESULTS_OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_OUT, "w", encoding="utf-8") as f:
        json.dump(
            {
                "checkpoint": str(CHECKPOINT),
                "checkpoint_sha256": ckpt_sha256,
                "results": results,
            },
            f,
            indent=2,
        )
    print(f"\nSaved full Experiment C2 results to: {RESULTS_OUT}", flush=True)


if __name__ == "__main__":
    main()
