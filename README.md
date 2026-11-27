# TinyBit — From-Scratch LittleBit-2 + Teacher Distillation

A clean, modular PyTorch recreation of Samsung Research's **LittleBit-2** (*Maximizing the Spectral Energy Gain in Sub-1-Bit LLMs via Latent Geometry Alignment*, ICML 2026, [arXiv:2603.00042](https://arxiv.org/abs/2603.00042)) paired with **Teacher–Student Knowledge Distillation QAT** so a larger open-weight model can refine the compressed model's weights.

## What's Implemented
- **`tinybit/quantization.py`**
  - `dual_svid_init`: Truncated SVD + Dual Sign-Value-Independent Decomposition + alternating scale refinement.
  - `joint_itq`: LittleBit-2 **Internal Latent Rotation** via Joint Iterative Quantization (orthogonal Procrustes solver) with zero inference overhead.
  - `SmoothSign` & `STESign`: custom autograd binarization for Quantization-Aware Training (QAT).
  - `pack_binary` / `unpack_binary`: true 1-bit packing into `uint8` (8 weights/byte).
- **`tinybit/layers.py`**
  - `LittleBitLinear`: factored forward pass `Y = ((((X * g) @ V_sign) * l) @ U_sign^T) * h + bias` with QAT mode and packed inference mode (`pack()`).
- **`tinybit/convert.py`**
  - `convert_model_to_littlebit`: in-place conversion of any PyTorch / Hugging Face model with per-layer Frobenius error and cosine similarity metrics.
  - `suggest_mixed_bpw`: error-aware mixed-BPW allocator (gives more rank to sensitive layers, less to easy layers, keeping the same total bit budget).
  - `pack_model` & `model_memory_report`: real serialized memory accounting.
- **`tinybit/distill.py`**
  - `QATDistillationTrainer`: trains the compressed student's latent factors and FP16 scales using a larger frozen teacher's soft logits (KL-divergence + CE loss).
- **`notebooks/littlebit2_colab.ipynb`**
  - Ready-to-run Google Colab notebook sized for **T4 / L4** GPUs: compresses `Qwen2.5-0.5B` to **0.25–0.5 BPW** and refines it with a frozen 4-bit `Qwen2.5-3B` teacher.

## Quick Local Verification (CPU, 0 Colab Units)
```bash
python -m unittest discover -s tests -v
```

## Running on Google Colab (T4 / L4)
1. Upload the `tinybit/` folder (or push this repo to GitHub and clone it) and open `notebooks/littlebit2_colab.ipynb` in Google Colab.
2. Select **L4 (24 GB)** (recommended for QAT + 3B teacher) or **T4 (16 GB)** (for initialization benchmarks & small QAT).
3. Run the cells top-to-bottom to compare **LittleBit v1 vs. LittleBit-2 (Joint-ITQ)**, run teacher-guided QAT, evaluate WikiText-2 perplexity, and export the packed sub-1-bit checkpoint.
