"""Weight-Space Programming ("Surgeon") toolkit for packed LittleBit-2 models.

Provides mechanistic inspection and surgical weight-editing primitives on
LittleBitLinear layers (which factorize every weight as
W_hat = diag(h) @ U_sign @ diag(l) @ V_sign^T @ diag(g)):

- Fast CPU loading of packed checkpoints without downloading dense weights
- Per-layer scale (h, g, l) outlier & dead-rank diagnostics
- Activation profiling via forward hooks
- Repetition-loop detection for generated text
- Surgical edits: ablate/rescale latent directions l[k], clamp scale outliers,
  and flip targeted packed binary bits in U_sign / V_sign
"""

from __future__ import annotations

from collections import Counter
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn as nn

from .convert import load_packed_littlebit_state_dict
from .layers import LittleBitLinear
from .quantization import pack_binary, unpack_binary


def load_packed_hf_model(
    model_id: str,
    checkpoint_path: str,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
):
    """Load a packed LittleBit-2 Hugging Face causal LM directly from a `.pt` state_dict.

    Only fetches the lightweight `config.json` and tokenizer from Hugging Face
    (not the dense pretrained weights), reconstructs packed LittleBitLinear layers,
    and loads the checkpoint into RAM.
    """
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    config = AutoConfig.from_pretrained(model_id)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_config(config)
    state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    n_restored = load_packed_littlebit_state_dict(model, state_dict, strict=True)
    model = model.to(device=device)
    # Cast non-packed float parameters (embeddings/norms/lm_head) to desired compute dtype
    if device == "cpu" and dtype == torch.float32:
        for mod in model.modules():
            if not isinstance(mod, LittleBitLinear):
                for p in mod.parameters(recurse=False):
                    if p.is_floating_point():
                        p.data = p.data.float()
    model.eval()
    return model, tokenizer, n_restored


def inspect_layer_scales(model: nn.Module) -> List[Dict[str, float]]:
    """Summarize scale statistics (h, g, l) across all LittleBitLinear layers."""
    rows = []
    for name, mod in model.named_modules():
        if isinstance(mod, LittleBitLinear):
            l_abs = mod.l.detach().float().abs()
            h_abs = mod.h.detach().float().abs()
            g_abs = mod.g.detach().float().abs()
            rows.append(
                {
                    "name": name,
                    "rank": mod.rank,
                    "bpw": mod.effective_bpw(),
                    "l_max": float(l_abs.max().item()),
                    "l_mean": float(l_abs.mean().item()),
                    "l_outlier_ratio": float((l_abs.max() / l_abs.mean().clamp(min=1e-8)).item()),
                    "h_max": float(h_abs.max().item()),
                    "g_max": float(g_abs.max().item()),
                    "top_l_idx": int(l_abs.argmax().item()),
                }
            )
    return rows


@torch.no_grad()
def profile_activations(
    model: nn.Module,
    input_ids: torch.Tensor,
) -> List[Dict[str, float]]:
    """Capture output norm and max-abs spikes for every LittleBitLinear layer."""
    records: List[Dict[str, float]] = []
    hooks = []

    def make_hook(layer_name: str):
        def _hook(_mod, _inp, out):
            t = out.detach().float()
            records.append(
                {
                    "name": layer_name,
                    "mean_abs": float(t.abs().mean().item()),
                    "max_abs": float(t.abs().max().item()),
                    "l2_norm": float(t.norm().item()),
                    "has_nan": bool(torch.isnan(t).any().item()),
                }
            )
        return _hook

    for name, mod in model.named_modules():
        if isinstance(mod, LittleBitLinear):
            hooks.append(mod.register_forward_hook(make_hook(name)))

    try:
        model(input_ids)
    finally:
        for h in hooks:
            h.remove()

    return records


def repetition_score(token_ids: Sequence[int], ngram: int = 4) -> float:
    """Return fraction of n-grams that are repeated (0.0 = no loops, -> 1.0 = stuck loop)."""
    if len(token_ids) < ngram:
        return 0.0
    ngrams = [tuple(token_ids[i : i + ngram]) for i in range(len(token_ids) - ngram + 1)]
    counts = Counter(ngrams)
    repeated = sum(c - 1 for c in counts.values() if c > 1)
    return repeated / len(ngrams)


def _get_littlebit_layer(model: nn.Module, layer_name: str) -> LittleBitLinear:
    modules = dict(model.named_modules())
    if layer_name not in modules or not isinstance(modules[layer_name], LittleBitLinear):
        raise KeyError(f"Layer {layer_name!r} is not a LittleBitLinear module.")
    return modules[layer_name]


@torch.no_grad()
def edit_latent_scales(
    model: nn.Module,
    layer_name: str,
    indices: Sequence[int],
    multiplier: float = 0.0,
) -> None:
    """Surgically ablate (multiplier=0.0) or rescale specific latent directions l[k]."""
    layer = _get_littlebit_layer(model, layer_name)
    idx = torch.tensor(list(indices), dtype=torch.long, device=layer.l.device)
    layer.l.data[idx] *= multiplier


@torch.no_grad()
def clamp_scale_outliers(
    model: nn.Module,
    layer_name: str,
    which: str = "h",
    max_sigma: float = 4.0,
) -> int:
    """Clamp extreme outlier entries in scale vector `h`, `g`, or `l` to mean +/- max_sigma * std.

    Returns number of entries clamped.
    """
    layer = _get_littlebit_layer(model, layer_name)
    vec = getattr(layer, which)
    v = vec.data.float()
    mean, std = v.mean(), v.std().clamp(min=1e-6)
    lo, hi = mean - max_sigma * std, mean + max_sigma * std
    clamped = v.clamp(min=lo, max=hi)
    n_changed = int((clamped != v).sum().item())
    vec.data.copy_(clamped.to(vec.dtype))
    return n_changed


@torch.no_grad()
def flip_packed_bits(
    model: nn.Module,
    layer_name: str,
    factor: str,
    coords: Sequence[Tuple[int, int]],
) -> None:
    """Directly flip specific binary sign entries (+1 <-> -1) in a packed LittleBitLinear layer."""
    layer = _get_littlebit_layer(model, layer_name)
    if not layer.is_packed:
        raise RuntimeError("flip_packed_bits requires a packed LittleBitLinear layer.")
    if factor == "u":
        shape = (layer.out_features, layer.rank)
        signs = unpack_binary(layer.u_packed, shape, dtype=torch.float32)
        for r_i, c_i in coords:
            signs[r_i, c_i] = -signs[r_i, c_i]
        layer.u_packed.copy_(pack_binary(signs)[0])
    elif factor == "v":
        shape = (layer.in_features, layer.rank)
        signs = unpack_binary(layer.v_packed, shape, dtype=torch.float32)
        for r_i, c_i in coords:
            signs[r_i, c_i] = -signs[r_i, c_i]
        layer.v_packed.copy_(pack_binary(signs)[0])
    else:
        raise ValueError("factor must be 'u' or 'v'.")
