"""Core mathematical primitives for LittleBit and LittleBit-2.

Implements:
- SmoothSign & STESign binarization with custom backward passes
- Joint-ITQ (Internal Latent Rotation via orthogonal Procrustes updates)
- Dual-SVID (Dual Sign-Value-Independent Decomposition) initialization
- Exact 1-bit packing/unpacking into uint8 tensors
- Rank <-> Bits-Per-Weight (BPW) budget calculation
"""

from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn


def _sign_no_zero(x: torch.Tensor) -> torch.Tensor:
    """Return strict {-1, +1} sign tensor (mapping 0 -> +1)."""
    s = torch.sign(x)
    return torch.where(s == 0, torch.ones_like(s), s)


class STESign(torch.autograd.Function):
    """Standard Straight-Through Estimator binarization clipped to [-1, 1]."""

    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(x)
        return _sign_no_zero(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        (x,) = ctx.saved_tensors
        mask = (x.abs() <= 1.0).to(grad_output.dtype)
        return grad_output * mask


class SmoothSign(torch.autograd.Function):
    """SmoothSign binarization from LittleBit / LittleBit-2.

    Forward: exact sign(x) in {-1, +1}.
    Backward: smooth proxy derivative based on tanh(beta * x_norm), where x_norm
    is normalized by mean(|x|) so gradients remain well-conditioned across scales.
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor, beta: float = 5.0) -> torch.Tensor:
        scale = x.detach().abs().mean().clamp(min=1e-6)
        x_norm = x / scale
        ctx.save_for_backward(x_norm)
        ctx.beta = beta
        ctx.inv_scale = 1.0 / scale
        return _sign_no_zero(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (x_norm,) = ctx.saved_tensors
        t = torch.tanh(ctx.beta * x_norm)
        # d/dx tanh(beta * x / scale) = (beta / scale) * (1 - tanh^2(...))
        # Clamp derivative magnitude for numerical stability during QAT.
        deriv = (ctx.beta * (1.0 - t * t)) * ctx.inv_scale
        grad_x = grad_output * deriv.clamp(max=10.0)
        return grad_x, None


def binarize(x: torch.Tensor, method: str = "smooth", beta: float = 5.0) -> torch.Tensor:
    """Binarize a tensor to {-1, +1} using SmoothSign or STE."""
    if method == "smooth":
        return SmoothSign.apply(x, beta)
    if method == "ste":
        return STESign.apply(x)
    raise ValueError(f"Unknown binarization method: {method!r}. Expected 'smooth' or 'ste'.")


def compute_rank_for_bpw(
    out_features: int,
    in_features: int,
    target_bpw: float,
    include_scale_overhead: bool = True,
    scale_bits: int = 16,
) -> int:
    """Compute the low-rank dimension r that achieves `target_bpw` bits per weight.

    Memory for a LittleBit layer (excluding optional bias):
      - Binary factors U_sign (d_out x r) + V_sign (d_in x r): (d_out + d_in) * r bits
      - FP16 scales h (d_out), g (d_in), l (r): scale_bits * (d_out + d_in + r) bits

    Effective BPW = ((d_out + d_in) * r + scale_bits * (d_out + d_in + r)) / (d_out * d_in)
    """
    if target_bpw <= 0:
        raise ValueError(f"target_bpw must be positive, got {target_bpw}")

    total_budget_bits = target_bpw * out_features * in_features
    if include_scale_overhead:
        numerator = total_budget_bits - scale_bits * (out_features + in_features)
        denominator = out_features + in_features + scale_bits
    else:
        numerator = total_budget_bits
        denominator = out_features + in_features

    rank = int(math.floor(numerator / max(denominator, 1)))
    max_rank = min(out_features, in_features)
    return max(1, min(rank, max_rank))


@torch.no_grad()
def joint_itq(
    u_hat: torch.Tensor,
    v_hat: torch.Tensor,
    num_iters: int = 30,
    seed: int = 42,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """LittleBit-2 Internal Latent Rotation via Joint Iterative Quantization (Joint-ITQ).

    Given low-rank SVD factors u_hat (d_out, r) and v_hat (d_in, r) such that
    W ~= u_hat @ v_hat.T, finds an orthogonal matrix R (r, r) with R.T @ R = I
    that aligns the concatenated latent matrix Z = [u_hat; v_hat] with the
    binary hypercube vertices {-1, +1}^r:

        min_{R, B} || B - Z R ||_F^2   s.t.  R^T R = I,  B in {-1, +1}

    Because (u_hat R)(v_hat R)^T = u_hat (R R^T) v_hat^T = u_hat v_hat^T,
    this rotation is exact in floating point and adds zero inference overhead.

    Returns:
        u_rot: (d_out, r) rotated left latent factor
        v_rot: (d_in, r) rotated right latent factor
        R:     (r, r) orthogonal rotation matrix
    """
    device = u_hat.device
    orig_dtype = u_hat.dtype
    u_fp32 = u_hat.float()
    v_fp32 = v_hat.float()
    r = u_fp32.shape[1]

    # Balance norms between U and V when d_out != d_in so neither dominates rotation.
    u_scale = u_fp32.norm().clamp(min=1e-8)
    v_scale = v_fp32.norm().clamp(min=1e-8)
    z = torch.cat([u_fp32 / u_scale, v_fp32 / v_scale], dim=0)  # (d_out + d_in, r)

    # Initialize R with a reproducible random orthogonal matrix (QR decomposition).
    gen = torch.Generator(device="cpu").manual_seed(seed)
    rand_mat = torch.randn(r, r, generator=gen, dtype=torch.float32)
    q, _ = torch.linalg.qr(rand_mat)
    R = q.to(device=device)

    for _ in range(num_iters):
        # 1. Binary projection step: B = sign(Z R)
        zr = z @ R
        B = _sign_no_zero(zr)

        # 2. Orthogonal Procrustes step: SVD(B^T Z) -> R = Psi @ Phi^T
        # Maximizes tr(B^T Z R) = <B, Z R>
        cross = B.T @ z  # (r, r)
        phi, _, psi_t = torch.linalg.svd(cross, full_matrices=False)
        R = psi_t.T @ phi.T

    u_rot = (u_fp32 @ R).to(orig_dtype)
    v_rot = (v_fp32 @ R).to(orig_dtype)
    return u_rot, v_rot, R.to(orig_dtype)


@torch.no_grad()
def _rank1_positive_approx(abs_mat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Rank-1 non-negative approximation |M| ~= a @ b^T via top singular vector."""
    u1, s1, vh1 = torch.linalg.svd(abs_mat.float(), full_matrices=False)
    # Top singular vectors of a non-negative matrix are non-negative up to a global sign.
    a = u1[:, 0].abs() * torch.sqrt(s1[0].clamp(min=1e-12))
    b = vh1[0, :].abs() * torch.sqrt(s1[0].clamp(min=1e-12))
    return a.clamp(min=1e-6), b.clamp(min=1e-6)


@torch.no_grad()
def dual_svid_init(
    weight: torch.Tensor,
    rank: int,
    use_itq: bool = True,
    itq_iters: int = 30,
    refine_scales_iters: int = 3,
    seed: int = 42,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Initialize LittleBit / LittleBit-2 parameters from a dense weight matrix W.

    Steps:
      1. Truncated SVD: W ~= U_r S_r V_r^T, split symmetrically:
         U_hat = U_r S_r^{1/2}, V_hat = V_r S_r^{1/2}.
      2. (LittleBit-2) If `use_itq=True`, apply Joint-ITQ internal latent rotation R:
         U_lat = U_hat R, V_lat = V_hat R.
      3. Dual-SVID: Factorize |U_lat| ~= h @ l_u^T and |V_lat| ~= g @ l_v^T,
         setting latent scale l = l_u * l_v.
      4. Closed-form alternating least-squares refinement of (h, g, l) with fixed
         binary signs to further reduce initial Frobenius error ||W - W_hat||_F.

    Returns:
        u_latent: (d_out, r) full-precision shadow latent factor
        v_latent: (d_in, r)  full-precision shadow latent factor
        h:        (d_out,)   row scaling vector
        g:        (d_in,)    column scaling vector
        l:        (r,)       latent/rank scaling vector
    """
    orig_dtype = weight.dtype
    w = weight.float()
    d_out, d_in = w.shape
    r = min(rank, d_out, d_in)

    # 1. Truncated SVD
    U, S, Vh = torch.linalg.svd(w, full_matrices=False)
    sqrt_s = torch.sqrt(S[:r].clamp(min=1e-12))
    u_hat = U[:, :r] * sqrt_s.unsqueeze(0)          # (d_out, r)
    v_hat = Vh[:r, :].T * sqrt_s.unsqueeze(0)       # (d_in, r)

    # 2. LittleBit-2 Joint-ITQ latent rotation
    if use_itq and r > 1:
        u_lat, v_lat, _ = joint_itq(u_hat, v_hat, num_iters=itq_iters, seed=seed)
    else:
        u_lat, v_lat = u_hat, v_hat

    # 3. Dual-SVID magnitude decomposition
    h, l_u = _rank1_positive_approx(u_lat.abs())
    g, l_v = _rank1_positive_approx(v_lat.abs())
    l = (l_u * l_v).clamp(min=1e-6)

    # 4. Fast alternating refinement of (h, g, l) for fixed binary signs
    u_sign = _sign_no_zero(u_lat)
    v_sign = _sign_no_zero(v_lat)

    for _ in range(refine_scales_iters):
        # Update h: W ~= diag(h) @ M, where M = (U_sign * l) @ (V_sign * g[:, None]).T
        M = (u_sign * l.unsqueeze(0)) @ (v_sign * g.unsqueeze(1)).T
        denom_h = (M * M).sum(dim=1).clamp(min=1e-12)
        h = ((w * M).sum(dim=1) / denom_h).clamp(min=-1e4, max=1e4)

        # Update g: W ~= N @ diag(g), where N = (U_sign * h[:, None] * l) @ V_sign.T
        N = (u_sign * h.unsqueeze(1) * l.unsqueeze(0)) @ v_sign.T
        denom_g = (N * N).sum(dim=0).clamp(min=1e-12)
        g = ((w * N).sum(dim=0) / denom_g).clamp(min=-1e4, max=1e4)

        # Update l via global scalar/per-rank least squares:
        # W ~= sum_k l_k (h * u_sign[:, k]) (g * v_sign[:, k])^T
        A = u_sign * h.unsqueeze(1)  # (d_out, r)
        B = v_sign * g.unsqueeze(1)  # (d_in, r)
        # Normal equations: ((A^T A) * (B^T B)) l = diag(A^T W B)
        gram = (A.T @ A) * (B.T @ B) + 1e-6 * torch.eye(r, device=w.device)
        rhs = (A * (w @ B)).sum(dim=0)
        l = torch.linalg.solve(gram, rhs)

    return (
        u_lat.to(orig_dtype),
        v_lat.to(orig_dtype),
        h.to(orig_dtype),
        g.to(orig_dtype),
        l.to(orig_dtype),
    )


@torch.no_grad()
def pack_binary(sign_tensor: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, ...]]:
    """Pack a {-1, +1} tensor into uint8 (8 weights per byte).

    Maps +1 -> bit 1, -1 -> bit 0.
    Returns (packed_uint8, original_shape).
    """
    orig_shape = tuple(sign_tensor.shape)
    flat = (sign_tensor.reshape(-1) > 0).to(torch.uint8)
    n = flat.numel()
    pad = (8 - (n % 8)) % 8
    if pad:
        flat = torch.cat([flat, torch.zeros(pad, dtype=torch.uint8, device=flat.device)])
    grouped = flat.view(-1, 8)
    shifts = torch.arange(8, dtype=torch.uint8, device=flat.device)
    packed = (grouped << shifts).sum(dim=1).to(torch.uint8)
    return packed, orig_shape


@torch.no_grad()
def unpack_binary(
    packed: torch.Tensor,
    orig_shape: Tuple[int, ...],
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Unpack a uint8 packed binary tensor back into {-1, +1} with `orig_shape`."""
    n = math.prod(orig_shape)
    shifts = torch.arange(8, dtype=torch.uint8, device=packed.device)
    bits = ((packed.unsqueeze(1) >> shifts) & 1).reshape(-1)[:n]
    return (bits.to(dtype) * 2.0 - 1.0).view(orig_shape)
