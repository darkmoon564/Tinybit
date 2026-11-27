"""LittleBitLinear: Sub-1-bit low-rank binary linear layer.

Supports two modes:
1. QAT / Training mode: maintains full-precision shadow latents (u_latent, v_latent)
   and FP16/FP32 multi-scale factors (h, g, l). Forward uses SmoothSign/STE binarization.
2. Packed / Inference mode (`pack()`): discards full-precision shadow latents and
   stores only 1-bit packed uint8 buffers (u_packed, v_packed) + FP16 scales.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn

from .quantization import (
    binarize,
    compute_rank_for_bpw,
    dual_svid_init,
    pack_binary,
    unpack_binary,
)


class LittleBitLinear(nn.Module):
    """Sub-1-bit linear layer implementing LittleBit / LittleBit-2."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int,
        bias: bool = True,
        binarize_method: str = "smooth",
        smooth_beta: float = 5.0,
        dtype: torch.dtype = torch.float32,
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.binarize_method = binarize_method
        self.smooth_beta = smooth_beta
        self.is_packed = False

        # Full-precision shadow latent factors (used during QAT)
        self.u_latent = nn.Parameter(
            torch.empty(out_features, rank, dtype=dtype, device=device)
        )
        self.v_latent = nn.Parameter(
            torch.empty(in_features, rank, dtype=dtype, device=device)
        )

        # Multi-scale compensation vectors: row (h), column (g), latent (l)
        self.h = nn.Parameter(torch.ones(out_features, dtype=dtype, device=device))
        self.g = nn.Parameter(torch.ones(in_features, dtype=dtype, device=device))
        self.l = nn.Parameter(torch.ones(rank, dtype=dtype, device=device))

        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features, dtype=dtype, device=device))
        else:
            self.register_parameter("bias", None)

        # Packed buffers (populated only when pack() is called)
        self.register_buffer("u_packed", None)
        self.register_buffer("v_packed", None)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.u_latent, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.v_latent, a=math.sqrt(5))
        nn.init.ones_(self.h)
        nn.init.ones_(self.g)
        nn.init.ones_(self.l)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    @classmethod
    @torch.no_grad()
    def from_linear(
        cls,
        linear: nn.Linear,
        target_bpw: float = 0.5,
        rank: Optional[int] = None,
        use_itq: bool = True,
        itq_iters: int = 30,
        refine_scales_iters: int = 3,
        binarize_method: str = "smooth",
        smooth_beta: float = 5.0,
        include_scale_overhead: bool = True,
        seed: int = 42,
    ) -> "LittleBitLinear":
        """Create a LittleBitLinear initialized from a pretrained nn.Linear layer."""
        out_f, in_f = linear.weight.shape
        if rank is None:
            rank = compute_rank_for_bpw(
                out_features=out_f,
                in_features=in_f,
                target_bpw=target_bpw,
                include_scale_overhead=include_scale_overhead,
            )

        layer = cls(
            in_features=in_f,
            out_features=out_f,
            rank=rank,
            bias=linear.bias is not None,
            binarize_method=binarize_method,
            smooth_beta=smooth_beta,
            dtype=linear.weight.dtype,
            device=linear.weight.device,
        )

        u_lat, v_lat, h, g, l = dual_svid_init(
            linear.weight.data,
            rank=rank,
            use_itq=use_itq,
            itq_iters=itq_iters,
            refine_scales_iters=refine_scales_iters,
            seed=seed,
        )
        layer.u_latent.data.copy_(u_lat)
        layer.v_latent.data.copy_(v_lat)
        layer.h.data.copy_(h)
        layer.g.data.copy_(g)
        layer.l.data.copy_(l)
        if linear.bias is not None and layer.bias is not None:
            layer.bias.data.copy_(linear.bias.data)

        return layer

    def _get_binary_factors(self, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.is_packed:
            u_sign = unpack_binary(self.u_packed, (self.out_features, self.rank), dtype=dtype)
            v_sign = unpack_binary(self.v_packed, (self.in_features, self.rank), dtype=dtype)
            return u_sign, v_sign
        u_sign = binarize(self.u_latent, method=self.binarize_method, beta=self.smooth_beta).to(dtype)
        v_sign = binarize(self.v_latent, method=self.binarize_method, beta=self.smooth_beta).to(dtype)
        return u_sign, v_sign

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Low-rank factored forward pass:
            Y = ((((X * g) @ V_sign) * l) @ U_sign^T) * h + bias
        """
        dtype = x.dtype
        u_sign, v_sign = self._get_binary_factors(dtype)
        g = self.g.to(dtype)
        l = self.l.to(dtype)
        h = self.h.to(dtype)

        # Project input -> latent space (r) -> output space (d_out)
        # Much cheaper than materializing the full (d_out x d_in) matrix!
        z = (x * g) @ v_sign          # [..., r]
        z = z * l                     # [..., r]
        out = (z @ u_sign.T) * h      # [..., d_out]

        if self.bias is not None:
            out = out + self.bias.to(dtype)
        return out

    @torch.no_grad()
    def reconstruct_weight(self) -> torch.Tensor:
        """Materialize the effective dense weight matrix W_hat for analysis/debugging."""
        dtype = self.h.dtype
        u_sign, v_sign = self._get_binary_factors(dtype)
        return (
            (u_sign * self.h.unsqueeze(1) * self.l.unsqueeze(0))
            @ (v_sign * self.g.unsqueeze(1)).T
        )

    @torch.no_grad()
    def pack(self, scale_dtype: torch.dtype = torch.float16) -> None:
        """Convert layer to compact packed inference mode.

        Packs binary factors to uint8 (1 bit per weight), casts scales to FP16,
        and deletes full-precision shadow latents to free memory.
        """
        if self.is_packed:
            return
        u_sign = binarize(self.u_latent, method="ste")
        v_sign = binarize(self.v_latent, method="ste")
        u_packed, _ = pack_binary(u_sign)
        v_packed, _ = pack_binary(v_sign)

        self.u_packed = u_packed
        self.v_packed = v_packed
        self.h = nn.Parameter(self.h.data.to(scale_dtype), requires_grad=False)
        self.g = nn.Parameter(self.g.data.to(scale_dtype), requires_grad=False)
        self.l = nn.Parameter(self.l.data.to(scale_dtype), requires_grad=False)
        if self.bias is not None:
            self.bias = nn.Parameter(self.bias.data.to(scale_dtype), requires_grad=False)

        # Free shadow latent parameters
        self.register_parameter("u_latent", None)
        self.register_parameter("v_latent", None)
        self.is_packed = True

    def packed_size_bytes(self, scale_bytes: int = 2) -> int:
        """Exact serialized footprint in bytes when packed (binary uint8 + FP16 scales)."""
        u_bytes = math.ceil((self.out_features * self.rank) / 8)
        v_bytes = math.ceil((self.in_features * self.rank) / 8)
        scales = (self.out_features + self.in_features + self.rank) * scale_bytes
        bias_bytes = self.out_features * scale_bytes if self.bias is not None else 0
        return u_bytes + v_bytes + scales + bias_bytes

    def effective_bpw(self, scale_bytes: int = 2) -> float:
        """True effective bits per weight including FP16 scales (excluding bias)."""
        u_bits = self.out_features * self.rank
        v_bits = self.in_features * self.rank
        scale_bits = (self.out_features + self.in_features + self.rank) * scale_bytes * 8
        return (u_bits + v_bits + scale_bits) / (self.out_features * self.in_features)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"rank={self.rank}, bpw={self.effective_bpw():.3f}, "
            f"bias={self.bias is not None}, packed={self.is_packed}"
        )
