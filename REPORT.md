# TinyBit Experimental Report: LittleBit-2 Sub-1-Bit Compression, Teacher Distillation, and Controlled Weight-Space Surgery

**Repository:** `darkmoon564/Tinybit`  
**Base Model:** `Qwen/Qwen2.5-0.5B` (24 transformer blocks, 168 linear projection modules, 494M total parameters)  
**Teacher Model:** `Qwen/Qwen2.5-3B` (frozen, same tokenizer for logit-level KL distillation)  
**Reference Papers:**
- Samsung Research, *LittleBit-2: Maximizing the Spectral Energy Gain in Sub-1-Bit LLMs via Latent Geometry Alignment* (ICML 2026, [arXiv:2603.00042](https://arxiv.org/abs/2603.00042))
- MIT CSAIL, *Sparks of Weight-Space Programming* (Nov 2026)

---

## 1. Executive Summary

We built a clean, from-scratch PyTorch implementation of **LittleBit-2** (`Dual-SVID` + `Joint-ITQ` internal latent rotation + `SmoothSign` QAT + exact 1-bit `uint8` packing), combined it with **3B Teacher–Student Knowledge Distillation**, and ran a sequence of **controlled, zero-gradient weight-space surgery experiments** (`Experiments A, B, C, C2, C3, C4, D`, plus a `1.0 BPW` scaling run) with paired bootstrap confidence intervals, matched controls, and SHA-256 declarative JSON patches.

**Headline Outcomes:**
1. **Verified Sub-1-Bit Compression:** Compressed all **168 linear projections** (358M weights across 24 blocks) from **682.55 MB (FP16)** down to **21.36 MB** at `0.5 BPW` (**32.0× smaller**) and **42.68 MB** at `1.0 BPW` (**16.0× smaller**).
2. **Teacher Distillation Recovery:** On `0.5 BPW`, 200 steps of `Qwen2.5-3B` KL+CE distillation reduced WikiText-2 perplexity from **470,301 → 185.86** (packed 64-chunk eval). At `1.0 BPW` (1,000 FineWeb-Edu steps), disjoint held-out FineWeb-Edu perplexity reached **92.96** (`25.50%` Top-1 accuracy) — a **2.35×** improvement over `0.5 BPW` (`218.59`).
3. **Controlled Weight-Space Surgery (Verified Findings & Honest Falsifications):**
   - **Mechanism Confirmed:** A `Q/K` compensation sanity check (`K8 × 0.3` + `Q8 × 1/0.3`) produced `ΔPPL = +0.03` (FineWeb) and `-0.01` (WikiText-2), confirming that `k_proj` scaling operates purely by **softening attention temperature** ($\text{softmax}(\alpha QK^\top / \sqrt{d_k})$).
   - **Preliminary Compression-Dependent Sensitivity (`K8 × 0.3` on 16K-token WT2):** Harmful on Dense FP16 (`+0.25`, `+1.25%`, `12/64` chunks improved), neutral at `1.0 BPW` (`-0.08`, `32/64`), and statistically significantly beneficial at `0.5 BPW` (`-0.67`, `55/64`, 95% CI `[-0.91, -0.47]` on WT2-trained; `-1.62`, `46/64`, 95% CI `[-2.42, -0.95]` on FineWeb-trained). Note: Dense FP16 is pretrained while compressed checkpoints underwent QAT, so the cleanest comparison is `1.0 BPW` vs. `0.5 BPW` FineWeb-1000.
   - **Falsified Hypotheses (Kept Out of Claims):**
     - `k_proj(1) × 0.3` appeared beneficial on a 24-passage set (`-5.09`, wide CI crossing zero) but degraded 16K-token WikiText-2 (`+2.41`, `10/64`).
     - Early activation spikes (`max_abs ≈ 217` in `layers.8.self_attn.k_proj`) are an **intrinsic architectural outlier** present across all bitrates, **not** uniquely predictive of in-domain repair: in Experiment D, non-spiky late layer `K15` outperformed `K8` at identical Frobenius perturbation norm (`||ΔW||_F = 3.52`) on both FineWeb-Edu (`-0.18`, `40/64`) and WikiText-2 (`-2.66`, `49/64`).
   - **Magnitude Limit:** Scalar `k_proj` gain edits shift PPL by ~0.1–0.3% (calibration/temperature effect), whereas representational capacity (`0.5 → 1.0 BPW`) shifts PPL by **2.35×–2.71×**.

---

## 2. Architecture & Exact Storage Accounting

Every `nn.Linear` inside the 24 transformer blocks (`q, k, v, o, gate, up, down` = 168 modules) is replaced by `LittleBitLinear`:
$$Y = \left(\left(\left((X \odot g)\, V_{\text{sign}}\right) \odot l\right) U_{\text{sign}}^\top\right) \odot h + b$$
where $U_{\text{sign}} \in \{\pm 1\}^{d_{\text{out}} \times r}$ and $V_{\text{sign}} \in \{\pm 1\}^{d_{\text{in}} \times r}$ are packed into `uint8` (8 weights/byte) and $h, g, l$ are FP16 scaling vectors. Initialization applies Truncated SVD → **Joint-ITQ** orthogonal rotation ($R^\top R = I$, zero inference overhead) → **Dual-SVID** scale factorization + alternating scale refinement.

### Exact Checkpoint Size Breakdown (`Qwen2.5-0.5B`)
| Component | Parameters | Dense FP16 | `1.0 BPW` Packed | `0.5 BPW` Packed |
|---|---:|---:|---:|---:|
| 168 Linear Projections (24 blocks) | 358M | 682.55 MB | **42.68 MB (16.0×)** | **21.36 MB (32.0×)** |
| Tied `embed_tokens` / `lm_head` + Norms | 136M | 259.74 MB | 259.74 MB (FP16) | 259.74 MB (FP16)* |
| **Total Saved Checkpoint (`.pt`)** | **494M** | **942.29 MB** | **302.77 MB** | **281.46 MB*** |

*\*Note: The initial 200-step WikiText-2 checkpoint was saved with FP32 embeddings (`519.48 MB`, total `541.17 MB`). Subsequent runs cast non-LittleBit parameters to FP16 before saving (`259.74 MB`).*

---

## 3. Compression & Teacher Distillation Results

All held-out evaluations below use **64 × 256 = 16,384 tokens** with exact token-weighted aggregate perplexity:
- **Disjoint FineWeb-Edu (In-Domain):** Streaming `HuggingFaceFW/fineweb-edu (sample-10BT)` after skipping the first 25,000 documents (zero training overlap).
- **WikiText-2 Test (OOD for FineWeb runs):** `Salesforce/wikitext (wikitext-2-raw-v1, test)`.

| Checkpoint | Training Data & Steps | Linear Packed | Disjoint FineWeb PPL | FW Top-1 | Held-Out WT2 PPL | WT2 Top-1 |
|---|---|---:|---:|---:|---:|---:|
| **Dense FP16 (`Qwen2.5-0.5B`)** | Pretrained baseline | 682.55 MB | — | — | **19.96** | **43.64%** |
| **LittleBit-2 `0.5 BPW` (init only)** | 0 steps (Dual-SVID + Joint-ITQ) | 21.36 MB | — | — | 470,301* | — |
| **LittleBit-2 `0.5 BPW` (WT2-200)** | WikiText-2, 200 steps (~0.8M tok) | 21.36 MB | — | — | 185.86 | 22.20% |
| **LittleBit-2 `0.5 BPW` (FW-1000)** | FineWeb-Edu, 1,000 steps (~4.1M tok) | 21.36 MB | 218.59 | 18.40% | 762.65 | 14.01% |
| **LittleBit-2 `1.0 BPW` (FW-1000)** | FineWeb-Edu, 1,000 steps (~4.1M tok) | 42.68 MB | **92.96** | **25.50%** | **281.43** | **18.96%** |

*\*Measured on 32 × 256 WT2 chunks prior to QAT. All 16K-token rows use 64 × 256 chunks. Note on WT2 baseline reconciliation for `0.5 BPW (FW-1000)`: the training script reported `744.06` (whole-corpus concatenation tokenization) whereas Experiment D reported `762.65` (line-by-line tokenization without oversized-sequence warning, shifting BPE merges at `\n\n` boundaries). To prevent future tokenization drift, `tinybit/eval_protocol.py` now freezes canonical chunking and logs `eval_tokens_sha256` alongside `checkpoint_sha256`.*

**Terminology Note:** Throughout this report, `0.5 BPW` and `1.0 BPW` refer specifically to the **168 packed linear projections (358M parameters)**; the complete saved checkpoints (`281.46 MB` and `302.77 MB`) retain FP16 embeddings and normalization layers (`259.74 MB`).

**Related Work & Research Positioning (as of Nov 2026):** Prior work has established gradient-free weight-space editing on Qwen repetition loops (Takehi et al., Nov 2, 2026), 4-bit CNN kernel repair (Urban, Nov 24, 2026), VLM fault repair (Aluguvelly, Nov 17, 2026), Self-WSP with random-search baselines (Ling et al., Nov 21, 2026), and sub-1-bit latent factorization (Lee & Kim, *LittleBit-2*, ICML 2026). Our contribution focuses on **controlled, compression-conditioned weight-space calibration of binary-factorized transformers** with immutable checkpoints, declarative SHA-256 patches, perturbation-norm-matched controls, and Holm-Bonferroni-adjusted blind evaluation (`scripts/experiment_e_blind_harness.py`).

**Numerical Stability Finding (T4 GPU):** Unscaled FP16 AMP during QAT overflowed to `NaN` around step ~420 due to `k_proj` activations exceeding `200` (squares approaching FP16 max `65,504`). Running the `0.5B` student in pure FP32 on `cuda:0` with the frozen `3B` teacher in native FP16 on `cuda:1` (+ NaN gradient guard + 50-step warmup) eliminated all `NaN`s across both 1,000-step runs.

---

## 4. Controlled Weight-Space Programming Experiments

All weight-space surgeries modified parameters **directly in weight space** (`training_steps: 0`, `optimizer: null`), keeping every base checkpoint immutable and exporting declarative SHA-256 JSON patches to `patches/`.

### 4.1 Pass 1–2: Diagnostic Profiling & Layer-23 Loop Attribution (`0.5 BPW` WT2-200)
- Activation profiling flagged massive early `k_proj` spikes (`layers.8`: `max_abs = 218.38`, `layers.1`: `148.26`, `layers.0`: `130.37`).
- Direct Logit Attribution onto the `"1960s / 1999 / ,"` repetition loop localized all top-15 loop-promoting latents to **Layer 23** (`self_attn.o_proj` & `mlp.down_proj`). Zeroing top-80 latents (`0.59%`) broke the `"1960s"` loop (`rep3: 0.60 → 0.14`) but degraded 4-sentence PPL (`328.17 → 492.40`) — a behavioral trade-off, not a net accuracy repair.
- Damping `k_proj(0, 1, 8) × 0.3` reduced 4-sentence diagnostic PPL (`328.17 → 323.83`), motivating controlled testing.

### 4.2 Experiments C & C2: Random & Norm-Matched Controls (24 Multi-Domain Passages, WT2-200)
On 24 held-out passages across Science, General, Math, and Code (`Baseline PPL = 730.88`, `Top-1 = 10.96%`):
- `k_proj(0,1,8) × 0.3`: **`-8.45` PPL** (beats all 3 random triples: `+0.52`, `-0.70`, `+0.17`).
- `k_proj(1) × 0.3` (`-5.09`, CI `[-21.9, +7.1]`) + `k_proj(8) × 0.3` (`-1.67`, `19/24` improved, CI `[-4.0, +0.7]`) summed linearly to `k_proj(1,8) × 0.3` (`-6.69`).
- **Norm-Matched Control (`k_proj(2) × 0.3`, `||W||_F = 7.60` vs. `k_proj(8)` `7.43`):** **`+20.44` PPL WORSE** (95% CI `[+6.6, +32.5]`, only `8/24` improved).

### 4.3 Experiments C3 & C4: Matched 16K-Token Dense FP16 vs. `0.5-BPW` WT2-200
| Condition | **0.5-BPW WT2 PPL** | **0.5-BPW ΔPPL** | **95% Boot CI** | **Impr** | **Dense FP16 ΔPPL** | **Dense Impr** | **DiD ($D$)** |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 185.86 | +0.00 | — | — | +0.00 (`19.96`) | — | +0.00 |
| **`k_proj(8) × 0.3`** | **185.19** | **`-0.67`** | **`[-0.91, -0.47]`** | **55/64** | **`+0.25`** (`[+0.18,+0.33]`) | 12/64 | **`-0.92` (`-1.61%` rel)** |
| `k_proj(1) × 0.3` | 188.27 | +2.41 | `[+1.73, +3.13]` | 10/64 | +0.93 | 2/64 | +1.48 |
| `k_proj(0,1,8) × 0.3` | 187.12 | +1.26 | `[+0.51, +1.90]` | 22/64 | +2.05 | 0/64 | -0.79 |
| `k_proj(2) × 0.3` (ctrl) | 189.97 | +4.11 | `[+3.39, +4.81]` | 8/64 | +0.31 | 12/64 | +3.80 |

**Key Takeaway:** C4 falsified `k_proj(1)` as a small-sample artifact (`+2.41` on 16K tokens) while confirming a tight, double-dissociated improvement on `k_proj(8)` (`55/64` chunks improved, `Top-1: 22.20% → 22.21%`, opposite sign to Dense FP16).

### 4.4 Experiment D: In-Domain Specificity, Perturbation-Norm Match & Q/K Sanity (`0.5 BPW` FW-1000)
| Condition | `\|\|ΔW\|\|_F` | **Disjoint FineWeb ΔPPL** | **FW 95% CI** | **FW Impr** | **WT2 ΔPPL (OOD)** | **WT2 95% CI** | **WT2 Impr** |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 0.00 | +0.00 (`218.59`) | — | — | +0.00 (`762.65`) | — | — |
| `K0 × 0.3` (early spike) | 15.92 | +0.38 | `[-0.20, +0.99]` | 28/64 | +7.24 | `[+4.20, +10.50]` | 20/64 |
| `K1 × 0.3` (early spike) | 5.74 | +3.39 | `[+2.44, +4.29]` | 12/64 | +7.16 | `[+3.57, +10.79]` | 24/64 |
| `K2 × 0.3` (early spike) | 5.12 | +0.41 | `[-0.14, +0.90]` | 25/64 | -4.07 | `[-6.83, -1.79]` | 34/64 |
| `K8 × 0.3` (early spike) | 5.13 | +0.12 | `[-0.09, +0.33]` | 33/64 | -1.62 | `[-2.42, -0.95]` | 46/64 |
| **`K15 × 0.3` (late, non-spiky)** | **3.52** | **`-0.18`** | **`[-0.37, -0.02]`** | **40/64** | **`-2.66`** | **`[-3.68, -1.74]`** | **49/64** |
| `K18 × 0.3` (late, non-spiky) | 4.20 | +0.12 | `[-0.08, +0.28]` | 23/64 | -1.92 | `[-2.65, -1.24]` | 51/64 |
| `K8_normmatch_K15` | **3.52** | +0.15 | `[-0.00, +0.30]` | 26/64 | -0.91 | `[-1.48, -0.41]` | 39/64 |
| **`QK_comp_L8_sanity`** | 5.13 | **+0.03** | `[-0.08, +0.13]` | 28/64 | **-0.01** | `[-0.33, +0.33]` | 31/64 |

### 4.5 Compression-Level Sensitivity Curve (`K8 × 0.3` Across Dense → `1.0 BPW` → `0.5 BPW`)
| Bitrate | `layers.8.k_proj` `max_abs` | `K8 × 0.3` WT2 ΔPPL | WT2 Impr | `K15 × 0.3` WT2 ΔPPL | `K2 × 0.3` WT2 ΔPPL |
|---|---:|---:|---:|---:|---:|
| Dense FP16 | — | `+0.25` (`+1.25%`) | 12/64 | — | `+0.31` |
| `1.0 BPW` (FW-1000) | 217.75 | `-0.08` (`-0.03%`) | 32/64 | `+2.46` | `+0.97` |
| `0.5 BPW` (FW-1000) | 216.62 | `-1.62` (`-0.21%`) | 46/64 | `-2.66` | `-4.07` |
| `0.5 BPW` (WT2-200) | 218.38 | `-0.67` (`-0.36%`) | 55/64 | — | `+4.11` |

### 4.6 Experiment E: Blind Weight-Space Repair Audit (`1.0-BPW` FW-1000, Locked 16K Test Sets)
- **Checkpoint SHA-256:** `607f0ed8405247667170a83e7baeeabae778a099bbca192cf182b8f8b54aadad`
- **Locked Test Token Hashes:** FineWeb-Edu (`skip=50,000`) `3fe770875697...` | WikiText-2 `5d9d7a643f04...`
- **Protocol:** Agent received only a 16-chunk calibration packet (`Cal PPL = 81.98`) with zero access to locked test sets, froze a declarative patch (`L23.mlp.down_proj × 0.85` based on its 97.5× peak-to-mean activation spike), and was audited with Holm-Bonferroni correction against manual, norm-matched random, and 5-trial random-search baselines.

| Condition | Target | `\|\|ΔW\|\|_F` | **FW PPL** | **FW ΔPPL** | **FW `p_holm`** | **FW Impr** | **WT2 PPL** | **WT2 ΔPPL** | **WT2 `p_holm`** | **WT2 Impr** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | None | 0.00 | 93.10 | +0.00 | — | — | 281.10 | +0.00 | — | — |
| Agent Blind Patch | `L23.mlp.down_proj × 0.85` | 3.90 | 95.82 | +2.72 | 0.000 | 0/64 | 287.09 | +5.99 | 0.000 | 1/64 |
| `Manual_K8_x0.3` | `L8.self_attn.k_proj × 0.3` | 6.41 | 93.28 | +0.18 | 0.000 | 22/64 | 281.08 | -0.02 | 0.940 | 30/64 |
| `Manual_K15_x0.3` | `L15.self_attn.k_proj × 0.3` | 3.90 | 93.50 | +0.40 | 0.000 | 16/64 | 283.53 | +2.43 | 0.000 | 12/64 |
| **`NormMatched_Random`** | `L2.mlp.gate_proj × 0.902` | **3.90** | **93.10** | **+0.00** | 0.994 | 31/64 | **279.80** | **`-1.30`** | **0.000** | **56/64** |
| **`RandomSearch_Best5`** | `L4.self_attn.q_proj × 0.7` | 6.86 | **93.04** | **`-0.05`** | 0.264 | **39/64** | **280.79** | **`-0.31`** | **0.018** | **36/64** |

**Takeaway:** A zero-feedback blind patch based purely on static activation spikes failed (`+2.72` FW, `+5.99` WT2), while both `RandomSearch_Best5` (using 16-chunk calibration feedback) and `NormMatched_Random` outperformed it and outperformed prior `0.5-BPW` manual patches (`K8`, `K15`). This independently confirms the *Self-WSP* (Ling et al., Nov 2026) finding that random/search baselines are essential controls and that iterative forward-pass feedback is necessary for reliable weight-space discovery.

### 4.7 Experiment F: Matched-Budget (5-Trial) Contrastive Latent-Subspace Loop Surgery (`1.0-BPW` FW-1000)
To test whether targeted individual latent-subspace edits (`ablate_latent_indices` on specific `l[k]` entries) with **matched 5-trial calibration feedback** beat random baselines on repetition loops and PPL, we scored all ~15,000 residual-writing latents (`mlp.down_proj`, `self_attn.o_proj`) by contrastive loop vs. non-loop logit attribution on 6 calibration prompts, selected the best of 5 trials per method under a shared calibration PPL guardrail, and audited on **12 completely unseen prompts + locked 16K FineWeb-Edu + locked 16K WikiText-2**:

| Method (Matched 5-Trial Budget) | Winning Patch | `\|\|ΔW\|\|_F` | **Unseen Rep3 ↓** | **Unseen Dist3 ↑** | **FW PPL** | **FW ΔPPL** | **FW `p_holm`** | **WT2 PPL** | **WT2 ΔPPL** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | None | 0.00 | 0.600 | 0.400 | 93.10 | +0.00 | — | 281.10 | +0.00 |
| Contrastive Subspace (`Best-of-5`) | `K=40 × 0.0` (18 in `L16.o`, 19 in `L23.down`) | 6.37 | 0.608 | 0.392 | 93.59 | +0.49 | 0.000 | 282.76 | +1.66 |
| **`Random_Subspace_Best5`** | `K=80 × 0.3` (distributed across 24 blocks) | **6.40** | **0.561** | **0.439** | **92.98** | **`-0.12`** | 0.052 | 281.46 | +0.36 |
| **`Random_Layer_Best5`** | `L6.mlp.down_proj × 0.85` | **4.38** | **0.522** | **0.478** | **93.06** | **`-0.04`** | 0.160 | **280.95** | **`-0.15`** |

**Conclusion:** Even with matched 5-trial calibration feedback and contrastive logit attribution, concentrated latent ablation (`L16.o_proj` + `L23.down_proj`) lost to **both** matched-budget random baselines on every locked held-out metric (`Rep3`, `Dist3`, `FW PPL`, `WT2 PPL`).

### 4.8 Experiment G: 10-Seed Random-Search Distribution & Compute Audit (`1.0-BPW` FW-1000)
Repeating both 5-trial random baselines across **10 independent seeds** (`~107s` GPU wall-clock per seed on a single T4) on the exact same calibration and locked held-out test sets confirmed this was not a single-seed fluke:

| Method (10 Seeds, Best-of-5) | Unseen Rep3 ↓ | Locked FW ΔPPL | Locked WT2 ΔPPL | Beat Baseline Rep3 | Beat Contrastive (FW & WT2) | Beat Contrastive ALL-3 |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 0.600 | +0.000 | +0.000 | — | — | — |
| Contrastive Subspace (6 attr + 5 trials) | 0.608 | +0.494 | +1.657 | 0/1 | — | — |
| **`Random_Layer_Best5` (10 seeds)** | **0.581 ± 0.021** | **+0.003 ± 0.046** | **-0.008 ± 0.366** | **8/10 (80%)** | **10/10 (100%)** | **8/10 (80%)** |
| **`Random_Subspace_Best5` (10 seeds)** | **0.568 ± 0.023** | **+0.024 ± 0.117** | **+0.296 ± 0.534** | **9/10 (90%)** | **10/10 (100%)** | **9/10 (90%)** |

---

## 5. Reproducibility & Repository Map

- **Core Library:** `tinybit/quantization.py`, `tinybit/layers.py`, `tinybit/convert.py`, `tinybit/distill.py`, `tinybit/surgeon.py`
- **Unit Tests (`6/6` passing):** `python -m unittest discover -s tests -v`
- **Training & Experiment Scripts:**
  - `scripts/train_fineweb_1000.py` (`--bpw 1.0 --steps 1000` / `--bpw 0.5 --steps 1000`)
  - `scripts/experiment_c_controls.py`, `scripts/experiment_c2_interaction.py`, `scripts/experiment_c3_dense_vs_quant.py`, `scripts/experiment_c4_matched_16k.py`, `scripts/experiment_d_indomain_specificity.py`
- **Saved Artifacts:** `results/experiment_c_results.json`, `results/experiment_c2_results.json`, `patches/*.json`

---

## 6. Next Research Milestone

With the `1.0 BPW` checkpoint reaching `92.96` FineWeb PPL and producing on-topic generations whose primary remaining defect is **token repetition loops** (`rep3 = 0.63–0.93`, e.g., `"the French, the French"`, `"12 - 12 - 12"`, `"200000000..."`), the highest-leverage next step is **targeted repetition-loop weight-space surgery** on the `1.0 BPW` model (targeting specific induction/copying attention heads and late MLP directions rather than uniform `k_proj` temperature scaling).
