"""Hessian-Aware LittleBit-2 + ARB-X Alternating Scale & Binary Sign Refinement.

Merges ideas from:
  - LittleBit-2 (ICML 2026): Dual-SVID + Joint-ITQ internal latent rotation
  - All for 1-Bit / AF1 (EMNLP 2026): Null-space-aware Cholesky whitening (W @ L)
  - ARB-LLM (ICLR 2025): Activation-weighted alternating scale & binary sign refinement
  - NanoQuant (ICML 2026): Sequential block-by-block input covariance calibration

All edits operate directly in weight space (zero backpropagation, zero extra storage).
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from .convert import CompressionReport, LayerStats, _set_module_by_name, _should_skip
from .layers import LittleBitLinear
from .quantization import (
    _rank1_positive_approx,
    _sign_no_zero,
    compute_rank_for_bpw,
    joint_itq,
)


@torch.no_grad()
def hessian_littlebit2_init(
    weight: torch.Tensor,
    hessian: torch.Tensor,
    rank: int,
    mean_x: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    use_itq: bool = True,
    itq_iters: int = 30,
    arb_iters: int = 5,
    flip_u_signs: bool = True,
    damp_ratio: float = 0.01,
    seed: int = 42,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor], float]:
    """Initialize and refine LittleBit-2 parameters minimizing activation-weighted error:
        min || (W - W_hat) X^T ||_F^2 = tr((W - W_hat) H (W - W_hat)^T)

    Steps:
      1. Tikhonov-damped Cholesky whitening: H = L L^T.
      2. Truncated SVD on whitened weight W_tilde = W L, then unwhiten V_hat = L^{-T} V_r S^{1/2}.
      3. LittleBit-2 Joint-ITQ orthogonal rotation R on (U_hat, V_hat).
      4. Dual-SVID scale init (h, g, l).
      5. ARB-X activation-weighted alternating refinement of (l, h, U_sign).
      6. Mean-shift bias compensation: b <- b + (W - W_hat) @ mean_x (if bias exists).

    Returns:
        u_lat, v_lat, h, g, l, new_bias, rel_output_err
    """
    orig_dtype = weight.dtype
    device = weight.device
    w = weight.float()
    d_out, d_in = w.shape
    r = min(rank, d_out, d_in)

    # 1. Damped Cholesky whitening H = L L^T
    H = hessian.to(device=device, dtype=torch.float32)
    H = 0.5 * (H + H.T)
    diag_mean = torch.diag(H).mean().clamp(min=1e-6)
    damp = damp_ratio * diag_mean
    H_damped = H + damp * torch.eye(d_in, device=device, dtype=torch.float32)

    try:
        L = torch.linalg.cholesky(H_damped)
    except RuntimeError:
        H_damped = H + (10.0 * damp) * torch.eye(d_in, device=device, dtype=torch.float32)
        L = torch.linalg.cholesky(H_damped)

    # 2. Hessian-aware truncated SVD on W_tilde = W @ L
    w_tilde = w @ L
    U, S, Vh = torch.linalg.svd(w_tilde, full_matrices=False)
    sqrt_s = torch.sqrt(S[:r].clamp(min=1e-12))
    u_hat = U[:, :r] * sqrt_s.unsqueeze(0)          # (d_out, r)
    v_tilde = Vh[:r, :].T * sqrt_s.unsqueeze(0)     # (d_in, r)

    # Unwhiten right factor: L^T @ v_hat = v_tilde -> v_hat = L^{-T} v_tilde
    v_hat = torch.linalg.solve_triangular(L.T, v_tilde, upper=True)

    # 3. LittleBit-2 Joint-ITQ internal latent rotation
    if use_itq and r > 1:
        u_lat, v_lat, _ = joint_itq(u_hat, v_hat, num_iters=itq_iters, seed=seed)
    else:
        u_lat, v_lat = u_hat, v_hat

    # 4. Dual-SVID initial scales
    h, l_u = _rank1_positive_approx(u_lat.abs())
    g, l_v = _rank1_positive_approx(v_lat.abs())
    l = (l_u * l_v).clamp(min=1e-6)

    u_sign = _sign_no_zero(u_lat)
    v_sign = _sign_no_zero(v_lat)

    # Precompute W @ H once for fast ARB-X iterations
    WH = w @ H_damped  # (d_out, d_in)
    B = v_sign * g.unsqueeze(1)  # (d_in, r)
    HB = H_damped @ B            # (d_in, r)
    BtHB = B.T @ HB              # (r, r)
    WHB = WH @ B                 # (d_out, r)

    # 5. ARB-X Activation-Weighted Alternating Refinement (l, h, U_sign)
    eye_r = torch.eye(r, device=device, dtype=torch.float32)
    for _ in range(arb_iters):
        # 5a. Exact closed-form update for latent scales l:
        # ((A^T A) * (B^T H B) + eps I) l = diag(A^T W H B)
        A = u_sign * h.unsqueeze(1)  # (d_out, r)
        gram_l = (A.T @ A) * BtHB + 1e-5 * eye_r
        rhs_l = (A * WHB).sum(dim=0)
        l = torch.linalg.solve(gram_l, rhs_l)

        # 5b. Exact closed-form update for row scales h:
        # h_i = (w_i^T H m_i) / (m_i^T H m_i), where M = (U_sign * l) @ B^T
        Ul = u_sign * l.unsqueeze(0)          # (d_out, r)
        num_h = (Ul * WHB).sum(dim=1)         # (d_out,)
        den_h = ((Ul @ BtHB) * Ul).sum(dim=1).clamp(min=1e-12)
        h = (num_h / den_h).clamp(min=-1e4, max=1e4)

        # 5c. Exact cyclic binary bit-flipping on U_sign (monotonically lowers output MSE!)
        if flip_u_signs:
            # Objective: || (W - diag(h) U_sign diag(l) B^T) L ||_F^2
            # Let C = diag(l) (B^T H B) diag(l), T = (W H B) diag(l)
            C = (l.unsqueeze(1) * BtHB) * l.unsqueeze(0)  # (r, r)
            T = WHB * l.unsqueeze(0)                      # (d_out, r)
            # Current projection P = (h[:, None] * U_sign) @ C -> maintain incrementally!
            A_cur = u_sign * h.unsqueeze(1)               # (d_out, r)
            P = A_cur @ C                                 # (d_out, r)
            for k in range(r):
                # Residual without column k: R_k = T[:, k] - (P[:, k] - A_cur[:, k] * C[k, k])
                r_k = T[:, k] - (P[:, k] - A_cur[:, k] * C[k, k])
                new_uk = _sign_no_zero(h * r_k)
                delta_a = (new_uk - u_sign[:, k]) * h
                if delta_a.abs().max() > 0:
                    u_sign[:, k] = new_uk
                    A_cur[:, k] = new_uk * h
                    P = P + delta_a.unsqueeze(1) * C[k, :].unsqueeze(0)

    # Re-solve l and h once after final bit-flips
    A = u_sign * h.unsqueeze(1)
    l = torch.linalg.solve((A.T @ A) * BtHB + 1e-5 * eye_r, (A * WHB).sum(dim=0))
    Ul = u_sign * l.unsqueeze(0)
    h = ((Ul * WHB).sum(dim=1) / ((Ul @ BtHB) * Ul).sum(dim=1).clamp(min=1e-12)).clamp(min=-1e4, max=1e4)

    # Measure relative activation-weighted output error ||(W - W_hat) L||_F / ||W L||_F
    w_hat = (u_sign * h.unsqueeze(1) * l.unsqueeze(0)) @ B.T
    diff = w - w_hat
    num_err = (diff * (diff @ H_damped)).sum().clamp(min=0.0).sqrt()
    den_err = (w * WH).sum().clamp(min=1e-12).sqrt()
    rel_out_err = float((num_err / den_err).item())

    # 6. Optional mean-shift bias compensation
    new_bias = None
    if bias is not None:
        new_bias = bias.float().clone()
        if mean_x is not None:
            mx = mean_x.to(device=device, dtype=torch.float32)
            new_bias = new_bias + (diff @ mx)
        new_bias = new_bias.to(orig_dtype)

    # Preserve exact ARB-X binary signs while restoring continuous shadow magnitudes
    # (normalized to ~0.05 mean-abs) so SmoothSign can freely flip signs during QAT!
    u_mag = u_lat.abs()
    u_mag = (u_mag / u_mag.mean().clamp(min=1e-6)) * 0.05
    v_mag = v_lat.abs()
    v_mag = (v_mag / v_mag.mean().clamp(min=1e-6)) * 0.05
    u_shadow = u_sign * u_mag.clamp(min=1e-4)
    v_shadow = v_sign * v_mag.clamp(min=1e-4)

    return (
        u_shadow.to(orig_dtype),
        v_shadow.to(orig_dtype),
        h.to(orig_dtype),
        g.to(orig_dtype),
        l.to(orig_dtype),
        new_bias,
        rel_out_err,
    )


@torch.no_grad()
def convert_model_hessian_littlebit2(
    model: nn.Module,
    cal_chunks: torch.Tensor,
    target_bpw: float = 1.0,
    use_itq: bool = True,
    itq_iters: int = 30,
    arb_iters: int = 5,
    flip_u_signs: bool = True,
    damp_ratio: float = 0.01,
    batch_size: int = 4,
    skip_patterns: Sequence[str] = ("lm_head", "embed_tokens", "wte", "wpe"),
    verbose: bool = True,
    seed: int = 42,
) -> CompressionReport:
    """Sequentially compress a Transformer block-by-block using Hessian-Aware LittleBit-2 + ARB-X.

    Because each block is compressed using the *actual* inputs propagated through the
    already-compressed earlier blocks (NanoQuant / GPTQ style), downstream layers
    automatically compensate for upstream quantization error!
    """
    model.eval()
    device = next(model.parameters()).device
    report = CompressionReport(use_itq=use_itq)

    # Check if model has standard HF `model.model.layers` block list for sequential compression
    blocks = None
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        blocks = list(model.model.layers)
        block_prefix = "model.layers"
    elif hasattr(model, "layers"):
        blocks = list(model.layers)
        block_prefix = "layers"

    def compress_module_group(target_pairs: List[Tuple[str, nn.Linear]], step_offset: int):
        # Collect H = X^T X / N and mean_x for every linear in `target_pairs` via forward hooks
        h_sums: Dict[str, torch.Tensor] = {}
        x_sums: Dict[str, torch.Tensor] = {}
        counts: Dict[str, int] = {}
        hooks = []

        def make_hook(lname: str):
            def _hook(_mod, inp):
                x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])  # [N, d_in]
                if lname not in h_sums:
                    h_sums[lname] = x.T @ x
                    x_sums[lname] = x.sum(dim=0)
                    counts[lname] = x.shape[0]
                else:
                    h_sums[lname] += x.T @ x
                    x_sums[lname] += x.sum(dim=0)
                    counts[lname] += x.shape[0]
            return _hook

        for lname, lin in target_pairs:
            hooks.append(lin.register_forward_pre_hook(make_hook(lname)))

        try:
            for start in range(0, cal_chunks.shape[0], batch_size):
                batch = cal_chunks[start : start + batch_size].to(device)
                model(input_ids=batch)
        finally:
            for h in hooks:
                h.remove()

        for j, (lname, lin) in enumerate(target_pairs):
            n = max(counts[lname], 1)
            H = h_sums[lname] / n
            mx = x_sums[lname] / n
            out_f, in_f = lin.weight.shape
            rank = compute_rank_for_bpw(out_f, in_f, target_bpw, include_scale_overhead=True)

            u_s, v_s, h_v, g_v, l_v, new_b, rel_out_err = hessian_littlebit2_init(
                weight=lin.weight.data,
                hessian=H,
                rank=rank,
                mean_x=mx,
                bias=lin.bias.data if lin.bias is not None else None,
                use_itq=use_itq,
                itq_iters=itq_iters,
                arb_iters=arb_iters,
                flip_u_signs=flip_u_signs,
                damp_ratio=damp_ratio,
                seed=seed + step_offset + j,
            )

            lb = LittleBitLinear(
                in_features=in_f,
                out_features=out_f,
                rank=rank,
                bias=lin.bias is not None,
                dtype=lin.weight.dtype,
                device=lin.weight.device,
            )
            lb.u_latent.data.copy_(u_s)
            lb.v_latent.data.copy_(v_s)
            lb.h.data.copy_(h_v)
            lb.g.data.copy_(g_v)
            lb.l.data.copy_(l_v)
            if new_b is not None and lb.bias is not None:
                lb.bias.data.copy_(new_b)

            orig_w = lin.weight.data.float()
            recon_w = lb.reconstruct_weight().float()
            cos_sim = torch.nn.functional.cosine_similarity(
                orig_w.reshape(1, -1), recon_w.reshape(1, -1)
            ).item()
            fp16_bytes = lin.weight.numel() * 2 + (lin.bias.numel() * 2 if lin.bias is not None else 0)

            _set_module_by_name(model, lname, lb)
            report.layers.append(
                LayerStats(
                    name=lname,
                    in_features=in_f,
                    out_features=out_f,
                    rank=rank,
                    effective_bpw=lb.effective_bpw(),
                    fp16_bytes=fp16_bytes,
                    packed_bytes=lb.packed_size_bytes(),
                    rel_frob_error=rel_out_err,
                    cosine_sim=float(cos_sim),
                )
            )
            # Free Hessian immediately
            del h_sums[lname], x_sums[lname]

    if blocks is not None:
        offset = 0
        for b_idx, blk in enumerate(blocks):
            pairs = [
                (f"{block_prefix}.{b_idx}.{sub_name}", sub_mod)
                for sub_name, sub_mod in blk.named_modules()
                if isinstance(sub_mod, nn.Linear) and not _should_skip(sub_name, skip_patterns)
            ]
            compress_module_group(pairs, offset)
            offset += len(pairs)
            if verbose:
                avg_err = sum(s.rel_frob_error for s in report.layers[-len(pairs) :]) / max(len(pairs), 1)
                print(f"  [Block {b_idx:2d}/{len(blocks)}] compressed {len(pairs)} proj | mean output err={avg_err:.4f}", flush=True)
    else:
        pairs = [
            (name, mod)
            for name, mod in model.named_modules()
            if isinstance(mod, nn.Linear) and not _should_skip(name, skip_patterns)
        ]
        compress_module_group(pairs, 0)

    return report
