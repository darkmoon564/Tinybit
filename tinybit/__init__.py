"""TinyBit: From-scratch PyTorch implementation of Samsung's LittleBit-2
(Sub-1-Bit LLM Quantization via Latent Factorization + Joint-ITQ Rotation)
with Teacher-Student Knowledge Distillation QAT.
"""

from .quantization import (
    SmoothSign,
    STESign,
    binarize,
    compute_rank_for_bpw,
    dual_svid_init,
    joint_itq,
    pack_binary,
    unpack_binary,
)
from .layers import LittleBitLinear
from .convert import (
    CompressionReport,
    LayerStats,
    convert_model_to_littlebit,
    load_packed_littlebit_state_dict,
    model_memory_report,
    pack_model,
    suggest_mixed_bpw,
)
from .distill import DistillationConfig, QATDistillationTrainer, distillation_loss
from .surgeon import (
    clamp_scale_outliers,
    edit_latent_scales,
    flip_packed_bits,
    inspect_layer_scales,
    load_packed_hf_model,
    profile_activations,
    repetition_score,
)

__all__ = [
    "SmoothSign",
    "STESign",
    "binarize",
    "compute_rank_for_bpw",
    "dual_svid_init",
    "joint_itq",
    "pack_binary",
    "unpack_binary",
    "LittleBitLinear",
    "CompressionReport",
    "LayerStats",
    "convert_model_to_littlebit",
    "model_memory_report",
    "suggest_mixed_bpw",
    "DistillationConfig",
    "QATDistillationTrainer",
    "distillation_loss",
]
