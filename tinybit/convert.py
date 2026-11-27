"""Model conversion, memory accounting, and error-guided mixed-BPW allocation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from .layers import LittleBitLinear


@dataclass
class LayerStats:
    name: str
    in_features: int
    out_features: int
    rank: int
    effective_bpw: float
    fp16_bytes: int
    packed_bytes: int
    rel_frob_error: float
    cosine_sim: float


@dataclass
class CompressionReport:
    layers: List[LayerStats] = field(default_factory=list)
    use_itq: bool = True

    @property
    def total_fp16_bytes(self) -> int:
        return sum(l.fp16_bytes for l in self.layers)

    @property
    def total_packed_bytes(self) -> int:
        return sum(l.packed_bytes for l in self.layers)

    @property
    def total_weights(self) -> int:
        return sum(l.in_features * l.out_features for l in self.layers)

    @property
    def avg_bpw(self) -> float:
        if self.total_weights == 0:
            return 0.0
        # Exclude bias from BPW average by summing layer_bpw * num_weights
        weighted = sum(l.effective_bpw * l.in_features * l.out_features for l in self.layers)
        return weighted / self.total_weights

    @property
    def compression_ratio(self) -> float:
        if self.total_packed_bytes == 0:
            return 1.0
        return self.total_fp16_bytes / self.total_packed_bytes

    @property
    def mean_rel_frob_error(self) -> float:
        if not self.layers:
            return 0.0
        return sum(l.rel_frob_error for l in self.layers) / len(self.layers)

    @property
    def mean_cosine_sim(self) -> float:
        if not self.layers:
            return 0.0
        return sum(l.cosine_sim for l in self.layers) / len(self.layers)

    def summary(self) -> str:
        mode = "LittleBit-2 (Dual-SVID + Joint-ITQ)" if self.use_itq else "LittleBit-v1 (Dual-SVID)"
        return (
            f"[{mode}]\n"
            f"  Converted layers : {len(self.layers)}\n"
            f"  Avg effective BPW: {self.avg_bpw:.4f}\n"
            f"  Linear FP16 size : {self.total_fp16_bytes / (1024**2):.2f} MB\n"
            f"  Linear Packed    : {self.total_packed_bytes / (1024**2):.2f} MB "
            f"({self.compression_ratio:.1f}x smaller)\n"
            f"  Mean Rel Frob Err: {self.mean_rel_frob_error:.4f}\n"
            f"  Mean Cosine Sim  : {self.mean_cosine_sim:.4f}"
        )


def _should_skip(name: str, skip_patterns: Sequence[str]) -> bool:
    lower = name.lower()
    return any(pat.lower() in lower for pat in skip_patterns)


def _set_module_by_name(root: nn.Module, name: str, new_module: nn.Module) -> None:
    parts = name.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], new_module)


@torch.no_grad()
def convert_model_to_littlebit(
    model: nn.Module,
    target_bpw: float = 0.5,
    per_layer_bpw: Optional[Dict[str, float]] = None,
    use_itq: bool = True,
    itq_iters: int = 30,
    refine_scales_iters: int = 3,
    binarize_method: str = "smooth",
    smooth_beta: float = 5.0,
    include_scale_overhead: bool = True,
    skip_patterns: Sequence[str] = ("lm_head", "embed_tokens", "wte", "wpe"),
    verbose: bool = False,
    seed: int = 42,
) -> CompressionReport:
    """In-place replace nn.Linear layers in `model` with LittleBitLinear layers.

    Args:
        model: Target PyTorch / Hugging Face model.
        target_bpw: Default target bits per weight (e.g., 0.1, 0.25, 0.5, 1.0).
        per_layer_bpw: Optional dict mapping layer full name -> custom target BPW.
        use_itq: Enable LittleBit-2 Joint-ITQ internal latent rotation.
        itq_iters: Number of Joint-ITQ alternating iterations.
        refine_scales_iters: Alternating scale refinement steps after Dual-SVID.
        skip_patterns: Substrings of module names to keep in original precision.
    """
    per_layer_bpw = per_layer_bpw or {}
    report = CompressionReport(use_itq=use_itq)

    # Collect targets first so we don't mutate during named_modules iteration.
    targets: List[Tuple[str, nn.Linear]] = [
        (name, mod)
        for name, mod in model.named_modules()
        if isinstance(mod, nn.Linear) and not _should_skip(name, skip_patterns)
    ]

    for idx, (name, linear) in enumerate(targets):
        layer_bpw = per_layer_bpw.get(name, target_bpw)
        orig_w = linear.weight.data.float()

        lb_layer = LittleBitLinear.from_linear(
            linear,
            target_bpw=layer_bpw,
            use_itq=use_itq,
            itq_iters=itq_iters,
            refine_scales_iters=refine_scales_iters,
            binarize_method=binarize_method,
            smooth_beta=smooth_beta,
            include_scale_overhead=include_scale_overhead,
            seed=seed + idx,
        )

        # Measure initialization fidelity before discarding original dense weights.
        recon_w = lb_layer.reconstruct_weight().float()
        rel_err = (orig_w - recon_w).norm() / orig_w.norm().clamp(min=1e-12)
        cos_sim = torch.nn.functional.cosine_similarity(
            orig_w.reshape(1, -1), recon_w.reshape(1, -1)
        ).item()

        fp16_bytes = linear.weight.numel() * 2 + (
            linear.bias.numel() * 2 if linear.bias is not None else 0
        )

        _set_module_by_name(model, name, lb_layer)

        stats = LayerStats(
            name=name,
            in_features=linear.in_features,
            out_features=linear.out_features,
            rank=lb_layer.rank,
            effective_bpw=lb_layer.effective_bpw(),
            fp16_bytes=fp16_bytes,
            packed_bytes=lb_layer.packed_size_bytes(),
            rel_frob_error=float(rel_err.item()),
            cosine_sim=float(cos_sim),
        )
        report.layers.append(stats)

        if verbose:
            print(
                f"[{idx + 1:3d}/{len(targets)}] {name:40s} "
                f"r={lb_layer.rank:4d} bpw={stats.effective_bpw:.3f} "
                f"err={stats.rel_frob_error:.4f} cos={stats.cosine_sim:.4f}"
            )

    return report


@torch.no_grad()
def pack_model(model: nn.Module, scale_dtype: torch.dtype = torch.float16) -> int:
    """Pack all LittleBitLinear layers in `model` for compact inference/storage.

    Returns the number of packed layers.
    """
    count = 0
    for mod in model.modules():
        if isinstance(mod, LittleBitLinear):
            mod.pack(scale_dtype=scale_dtype)
            count += 1
    return count


@torch.no_grad()
def load_packed_littlebit_state_dict(
    model: nn.Module,
    state_dict: Dict[str, torch.Tensor],
    strict: bool = True,
) -> int:
    """Replace nn.Linear modules in `model` with packed LittleBitLinear shells
    inferred from `state_dict` and load all packed weights + scales.

    Works on an uninitialized model skeleton (e.g., `AutoModelForCausalLM.from_config`)
    so no dense pretrained weights or SVD/ITQ recomputation are needed.

    Returns the number of LittleBitLinear layers restored.
    """
    # Find all layer prefixes that have packed LittleBit buffers in state_dict
    packed_prefixes = sorted(
        k[: -len(".u_packed")]
        for k in state_dict.keys()
        if k.endswith(".u_packed")
    )

    for prefix in packed_prefixes:
        h_t = state_dict[f"{prefix}.h"]
        g_t = state_dict[f"{prefix}.g"]
        l_t = state_dict[f"{prefix}.l"]
        has_bias = f"{prefix}.bias" in state_dict

        out_f = int(h_t.shape[0])
        in_f = int(g_t.shape[0])
        rank = int(l_t.shape[0])
        scale_dtype = h_t.dtype

        lb = LittleBitLinear(
            in_features=in_f,
            out_features=out_f,
            rank=rank,
            bias=has_bias,
            dtype=scale_dtype,
        )
        # Switch immediately to packed layout so buffer/param keys match state_dict
        lb.pack(scale_dtype=scale_dtype)
        _set_module_by_name(model, prefix, lb)

    model.load_state_dict(state_dict, strict=strict)
    return len(packed_prefixes)


def model_memory_report(model: nn.Module) -> Dict[str, float]:
    """Compute actual serialized memory footprint (MB) of a model containing LittleBitLinear."""
    lb_bytes = 0
    other_bytes = 0

    lb_param_ids = set()
    for mod in model.modules():
        if isinstance(mod, LittleBitLinear):
            lb_bytes += mod.packed_size_bytes()
            for p in mod.parameters(recurse=False):
                lb_param_ids.add(id(p))
            for b in mod.buffers(recurse=False):
                lb_param_ids.add(id(b))

    for p in model.parameters():
        if id(p) not in lb_param_ids:
            other_bytes += p.numel() * p.element_size()

    return {
        "littlebit_packed_mb": lb_bytes / (1024**2),
        "other_params_mb": other_bytes / (1024**2),
        "total_packed_mb": (lb_bytes + other_bytes) / (1024**2),
    }


def suggest_mixed_bpw(
    report: CompressionReport,
    target_avg_bpw: float,
    min_bpw: float = 0.15,
    max_bpw: float = 1.0,
) -> Dict[str, float]:
    """Allocate per-layer target BPWs proportional to each layer's reconstruction error.

    Layers with higher quantization error receive more rank/bits, while easy layers
    receive fewer bits, keeping the overall parameter-weighted average BPW near
    `target_avg_bpw`.
    """
    if not report.layers:
        return {}

    weights = [l.in_features * l.out_features for l in report.layers]
    total_w = sum(weights)
    errors = [max(l.rel_frob_error, 1e-4) for l in report.layers]
    mean_err = sum(e * w for e, w in zip(errors, weights)) / total_w

    raw = {}
    for layer, err in zip(report.layers, errors):
        scaled = target_avg_bpw * (err / mean_err)
        raw[layer.name] = max(min_bpw, min(max_bpw, scaled))

    # Re-normalize once to stay close to the global bit budget.
    achieved = (
        sum(raw[l.name] * w for l, w in zip(report.layers, weights)) / total_w
    )
    if achieved > 0:
        factor = target_avg_bpw / achieved
        for name in raw:
            raw[name] = max(min_bpw, min(max_bpw, raw[name] * factor))

    return raw
