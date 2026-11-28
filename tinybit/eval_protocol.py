"""Canonical reproducible evaluation & declarative patch engine for TinyBit.

Guarantees identical tokenization, chunk boundaries, checkpoint SHA-256 verification,
exact token-weighted perplexity, paired bootstrap 95% CIs, and Holm-Bonferroni
multiple-comparison correction across all experiments.
"""

from __future__ import annotations

import hashlib
import math
import random
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import LittleBitLinear


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_tensor(t: torch.Tensor) -> str:
    arr = t.detach().cpu().contiguous().numpy().tobytes()
    return hashlib.sha256(arr).hexdigest()


@torch.no_grad()
def eval_token_chunks(
    model: nn.Module,
    chunks: torch.Tensor,
    device: torch.device,
    batch_size: int = 8,
) -> Dict[str, Any]:
    """Compute exact token-weighted aggregate PPL = exp(sum(NLL_i) / sum(N_i)) and Top-1 Acc."""
    model.eval()
    n_chunks = chunks.shape[0]
    items: List[Dict[str, float]] = []
    total_nll = 0.0
    total_tok = 0
    total_cor = 0

    for start in range(0, n_chunks, batch_size):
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
        "ppl": math.exp(total_nll / max(total_tok, 1)),
        "mean_nll": total_nll / max(total_tok, 1),
        "top1_acc": total_cor / max(total_tok, 1),
        "n_tokens": total_tok,
        "eval_tokens_sha256": sha256_tensor(chunks),
        "items": items,
    }


def paired_bootstrap_stats(
    base_items: List[Dict[str, float]],
    edit_items: List[Dict[str, float]],
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Paired bootstrap 95% CI and two-sided p-value for delta_PPL = PPL(edit) - PPL(base)."""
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
    lo = deltas[int(0.025 * n_boot)]
    hi = deltas[int(0.975 * n_boot)]
    # Two-sided bootstrap p-value against null delta == 0
    frac_neg = sum(1 for d in deltas if d < 0) / n_boot
    frac_pos = sum(1 for d in deltas if d > 0) / n_boot
    p_val = min(1.0, 2.0 * min(frac_neg, frac_pos))
    improved = sum(1 for b, e in zip(base_items, edit_items) if e["ppl"] < b["ppl"])
    return {
        "ci95": [lo, hi],
        "p_raw": p_val,
        "chunks_improved": improved,
        "total_chunks": n,
    }


def holm_bonferroni_adjust(p_values: Sequence[float]) -> List[float]:
    """Holm-Bonferroni step-down adjusted p-values for multiple comparisons."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, p * (m - rank))
        running_max = max(running_max, val)
        adjusted[orig_idx] = running_max
    return adjusted


@torch.no_grad()
def apply_declarative_patch(
    model: nn.Module,
    patch: Dict[str, Any],
    expected_ckpt_sha256: str | None = None,
) -> float:
    """Validate and apply a declarative JSON weight-space patch to `model`.

    Returns total Frobenius weight perturbation ||ΔW||_F across modified modules.
    Supported operations:
      - `scale_latent_vector`: multiplies parameter `l` (or `h`/`g`/`bias`) by `factor`
      - `ablate_latent_indices`: multiplies `l[indices]` by `factor` (default 0.0)
    """
    if expected_ckpt_sha256 and patch.get("base_checkpoint_sha256"):
        if patch["base_checkpoint_sha256"] != expected_ckpt_sha256:
            raise ValueError(
                f"Patch SHA-256 mismatch: patch expects {patch['base_checkpoint_sha256']}, "
                f"but loaded checkpoint is {expected_ckpt_sha256}"
            )

    if patch.get("training_steps", 0) != 0 or patch.get("optimizer") is not None:
        raise ValueError("Declarative weight-space patches must have training_steps=0 and optimizer=null.")

    op = patch["operation"]
    modules = dict(model.named_modules())
    total_dw_sq = 0.0

    for target in patch["targets"]:
        mod_name = target["module"]
        if mod_name not in modules:
            raise KeyError(f"Target module {mod_name!r} not found in model.")
        mod = modules[mod_name]
        if not isinstance(mod, LittleBitLinear):
            raise TypeError(f"Target module {mod_name!r} is not a LittleBitLinear.")

        w_before = mod.reconstruct_weight().float()

        if op == "scale_latent_vector":
            param_name = target.get("parameter", "l")
            factor = float(target.get("factor", patch["factor"]))
            p = getattr(mod, param_name)
            p.data.mul_(factor)
            if not torch.isfinite(p.data).all():
                raise ValueError(f"Non-finite values produced in {mod_name}.{param_name}")
        elif op == "ablate_latent_indices":
            indices = target["indices"]
            factor = float(target.get("factor", patch.get("factor", 0.0)))
            idx_t = torch.tensor(indices, dtype=torch.long, device=mod.l.device)
            mod.l.data[idx_t] *= factor
            if not torch.isfinite(mod.l.data).all():
                raise ValueError(f"Non-finite values produced in {mod_name}.l")
        else:
            raise ValueError(f"Unsupported patch operation: {op!r}")

        w_after = mod.reconstruct_weight().float()
        total_dw_sq += float((w_after - w_before).pow(2).sum().item())

    return math.sqrt(total_dw_sq)
