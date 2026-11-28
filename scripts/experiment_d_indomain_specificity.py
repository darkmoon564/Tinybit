"""Experiment D: In-Domain (Disjoint FineWeb-Edu) vs. OOD (WikiText-2) Specificity,
Perturbation-Norm-Matched Controls, and Q/K Temperature Compensation Check.

Evaluates the immutable 1,000-step FineWeb-Edu 0.5-BPW LittleBit-2 checkpoint on:
  1. Disjoint held-out FineWeb-Edu (64 x 256 = 16,384 tokens, skipping first 25,000 docs)
  2. Held-out WikiText-2 test (64 x 256 = 16,384 tokens, document-level tokenization)

Tests:
  - Baseline
  - Early spike layers (x0.3): K0, K1, K2, K8
  - Non-spiky late layers (x0.3): K15, K16, K18
  - Control 1 (Exact ||ΔW||_F match): K8 scaled to exact ||ΔW||_F of K15 x0.3
  - Control 2 (Q/K Temperature Compensation): K8 x0.3 + Q8 x(1/0.3) (weights + biases)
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
from datasets import load_dataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tinybit.layers import LittleBitLinear
from tinybit.surgeon import load_packed_hf_model, repetition_score

MODEL_ID = "Qwen/Qwen2.5-0.5B"
RESULTS_OUT = Path("experiment_d_results.json")


def find_1000step_checkpoint() -> Path:
    if len(sys.argv) > 1:
        p = Path(sys.argv[1])
        if p.exists():
            return p
    direct = [
        Path("qwen2.5-0.5b-littlebit2-0.5bpw-fineweb-1000steps.pt"),
        Path("/kaggle/working/qwen2.5-0.5b-littlebit2-0.5bpw-fineweb-1000steps.pt"),
        ROOT / "checkpoints" / "qwen2.5-0.5b-littlebit2-0.5bpw-fineweb-1000steps.pt",
    ]
    for p in direct:
        if p.exists():
            return p
    kaggle_in = Path("/kaggle/input")
    if kaggle_in.exists():
        matches = list(kaggle_in.rglob("*fineweb*1000*.pt"))
        if matches:
            return matches[0]
    raise FileNotFoundError(
        "Could not find qwen2.5-0.5b-littlebit2-0.5bpw-fineweb-1000steps.pt. "
        "Pass its path as CLI arg or run from /kaggle/working."
    )


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_disjoint_fineweb_chunks(
    tokenizer,
    skip_docs: int = 25000,
    num_chunks: int = 64,
    seq_len: int = 256,
) -> torch.Tensor:
    """Stream FineWeb-Edu after skipping `skip_docs` docs (zero training overlap)."""
    ds = load_dataset(
        "HuggingFaceFW/fineweb-edu",
        name="sample-10BT",
        split="train",
        streaming=True,
    ).skip(skip_docs)

    buf: List[int] = []
    chunks: List[torch.Tensor] = []
    for row in ds:
        text = row.get("text", "")
        if len(text) < 100:
            continue
        ids = tokenizer.encode(text, add_special_tokens=False)
        ids.append(tokenizer.eos_token_id)
        buf.extend(ids)
        while len(buf) >= seq_len and len(chunks) < num_chunks:
            chunks.append(torch.tensor(buf[:seq_len], dtype=torch.long))
            buf = buf[seq_len:]
        if len(chunks) >= num_chunks:
            break
    return torch.stack(chunks)


def build_wt2_chunks_clean(
    tokenizer,
    num_chunks: int = 64,
    seq_len: int = 256,
) -> torch.Tensor:
    """Tokenize WikiText-2 test line-by-line (no oversized sequence warning) into exact 256-token chunks."""
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    buf: List[int] = []
    chunks: List[torch.Tensor] = []
    sep_ids = tokenizer.encode("\n\n", add_special_tokens=False)
    for row in ds:
        text = row["text"]
        if not text.strip():
            continue
        ids = tokenizer.encode(text, add_special_tokens=False)
        buf.extend(ids)
        buf.extend(sep_ids)
        while len(buf) >= seq_len and len(chunks) < num_chunks:
            chunks.append(torch.tensor(buf[:seq_len], dtype=torch.long))
            buf = buf[seq_len:]
        if len(chunks) >= num_chunks:
            break
    return torch.stack(chunks)


@torch.no_grad()
def eval_chunks(model, chunk_tensor: torch.Tensor, device: torch.device, batch_size: int = 8) -> Dict:
    model.eval()
    N = chunk_tensor.shape[0]
    items = []
    total_nll, total_tok, total_cor = 0.0, 0, 0
    for start in range(0, N, batch_size):
        batch = chunk_tensor[start : start + batch_size].to(device)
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
        "ppl": math.exp(total_nll / total_tok),
        "top1_acc": total_cor / total_tok,
        "n_tokens": total_tok,
        "items": items,
    }


def paired_bootstrap_ci(base_items, edit_items, n_boot=1000, seed=42) -> Tuple[float, float, int]:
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
    improved = sum(1 for b, e in zip(base_items, edit_items) if e["ppl"] < b["ppl"])
    return deltas[int(0.025 * n_boot)], deltas[int(0.975 * n_boot)], improved


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    ckpt_path = find_1000step_checkpoint()
    ckpt_sha = sha256_file(ckpt_path)

    print(f"Loading immutable 1,000-step checkpoint on {device} ({dtype}): {ckpt_path}", flush=True)
    model, tokenizer, n_layers = load_packed_hf_model(
        MODEL_ID, str(ckpt_path), device=str(device), dtype=dtype
    )
    print(f"Loaded {n_layers} packed linear projections in {time.time() - t0:.1f}s", flush=True)

    print("Building disjoint FineWeb-Edu (skip 25,000 docs) & WikiText-2 16K-token eval sets...", flush=True)
    fw_chunks = build_disjoint_fineweb_chunks(tokenizer, skip_docs=25000, num_chunks=64, seq_len=256)
    wt_chunks = build_wt2_chunks_clean(tokenizer, num_chunks=64, seq_len=256)
    print(f"Ready: FineWeb-Edu {tuple(fw_chunks.shape)} | WikiText-2 {tuple(wt_chunks.shape)}\n", flush=True)

    mods = dict(model.named_modules())
    k_layers = {i: mods[f"model.layers.{i}.self_attn.k_proj"] for i in range(24)}
    q_layers = {i: mods[f"model.layers.{i}.self_attn.q_proj"] for i in range(24)}

    orig_k_l = {i: m.l.data.clone() for i, m in k_layers.items()}
    orig_k_b = {i: (m.bias.data.clone() if m.bias is not None else None) for i, m in k_layers.items()}
    orig_q_l = {i: m.l.data.clone() for i, m in q_layers.items()}
    orig_q_b = {i: (m.bias.data.clone() if m.bias is not None else None) for i, m in q_layers.items()}

    def restore():
        for i in range(24):
            k_layers[i].l.data.copy_(orig_k_l[i])
            if orig_k_b[i] is not None:
                k_layers[i].bias.data.copy_(orig_k_b[i])
            q_layers[i].l.data.copy_(orig_q_l[i])
            if orig_q_b[i] is not None:
                q_layers[i].bias.data.copy_(orig_q_b[i])

    # Measure Frobenius norms ||W||_F of candidate k_proj layers
    k_norms = {
        i: float(k_layers[i].reconstruct_weight().float().norm().item())
        for i in (0, 1, 2, 8, 15, 16, 18)
    }
    print("k_proj Frobenius norms ||W||_F:", {k: round(v, 3) for k, v in k_norms.items()}, flush=True)

    # Exact perturbation-norm-matched alpha for K8 to match ||ΔW||_F of K15 x0.3 (= 0.7 * ||W_k15||_F)
    delta_k15 = 0.7 * k_norms[15]
    alpha_k8_matched_k15 = max(0.0, 1.0 - delta_k15 / k_norms[8])
    print(
        f"Perturbation-norm match: ||ΔW_k15(x0.3)||_F = {delta_k15:.3f} -> "
        f"K8 alpha = {alpha_k8_matched_k15:.4f} gives identical ||ΔW||_F = {(1 - alpha_k8_matched_k15) * k_norms[8]:.3f}\n",
        flush=True,
    )

    # Condition definitions: (name, apply_fn, delta_w_norm)
    conditions = [
        ("Baseline", lambda: None, 0.0),
        ("K0_x0.3", lambda: k_layers[0].l.data.mul_(0.3), 0.7 * k_norms[0]),
        ("K1_x0.3", lambda: k_layers[1].l.data.mul_(0.3), 0.7 * k_norms[1]),
        ("K2_x0.3", lambda: k_layers[2].l.data.mul_(0.3), 0.7 * k_norms[2]),
        ("K8_x0.3", lambda: k_layers[8].l.data.mul_(0.3), 0.7 * k_norms[8]),
        ("K15_x0.3_late", lambda: k_layers[15].l.data.mul_(0.3), 0.7 * k_norms[15]),
        ("K16_x0.3_late", lambda: k_layers[16].l.data.mul_(0.3), 0.7 * k_norms[16]),
        ("K18_x0.3_late", lambda: k_layers[18].l.data.mul_(0.3), 0.7 * k_norms[18]),
        (
            f"K8_normmatch_K15",
            lambda: k_layers[8].l.data.mul_(alpha_k8_matched_k15),
            (1.0 - alpha_k8_matched_k15) * k_norms[8],
        ),
        (
            "QK_comp_L8_sanity",
            lambda: (
                k_layers[8].l.data.mul_(0.3),
                k_layers[8].bias.data.mul_(0.3) if k_layers[8].bias is not None else None,
                q_layers[8].l.data.mul_(1.0 / 0.3),
                q_layers[8].bias.data.mul_(1.0 / 0.3) if q_layers[8].bias is not None else None,
            ),
            0.7 * k_norms[8],
        ),
    ]

    header = (
        f"{'Condition':19s} | {'||dW||':>6s} | "
        f"{'FW PPL':>7s} {'FW dPPL':>8s} {'FW 95% CI':>16s} {'Impr':>5s} {'Top1%':>6s} | "
        f"{'WT2 PPL':>7s} {'WT2 dPPL':>8s} {'WT2 95% CI':>16s} {'Impr':>5s} {'Top1%':>6s}"
    )
    print(header, flush=True)
    print("-" * len(header), flush=True)

    base_fw = None
    base_wt = None
    rows = []

    for cname, apply_fn, dw in conditions:
        restore()
        apply_fn()

        rfw = eval_chunks(model, fw_chunks, device, batch_size=8)
        rwt = eval_chunks(model, wt_chunks, device, batch_size=8)

        if base_fw is None:
            base_fw, base_wt = rfw, rwt
            fw_ci = (0.0, 0.0, 0)
            wt_ci = (0.0, 0.0, 0)
        else:
            fw_ci = paired_bootstrap_ci(base_fw["items"], rfw["items"])
            wt_ci = paired_bootstrap_ci(base_wt["items"], rwt["items"])

        dfw = rfw["ppl"] - base_fw["ppl"]
        dwt = rwt["ppl"] - base_wt["ppl"]
        fw_ci_s = f"[{fw_ci[0]:+6.2f},{fw_ci[1]:+6.2f}]" if cname != "Baseline" else "        —       "
        wt_ci_s = f"[{wt_ci[0]:+6.2f},{wt_ci[1]:+6.2f}]" if cname != "Baseline" else "        —       "
        fw_imp_s = f"{fw_ci[2]:2d}/64" if cname != "Baseline" else "  —  "
        wt_imp_s = f"{wt_ci[2]:2d}/64" if cname != "Baseline" else "  —  "

        print(
            f"{cname:19s} | {dw:6.2f} | "
            f"{rfw['ppl']:7.2f} {dfw:+8.2f} {fw_ci_s:>16s} {fw_imp_s:>5s} {100*rfw['top1_acc']:5.2f}% | "
            f"{rwt['ppl']:7.2f} {dwt:+8.2f} {wt_ci_s:>16s} {wt_imp_s:>5s} {100*rwt['top1_acc']:5.2f}%",
            flush=True,
        )

        rows.append(
            {
                "condition": cname,
                "delta_w_frobenius": dw,
                "fineweb_ppl": rfw["ppl"],
                "fineweb_dppl": dfw,
                "fineweb_ci95": [fw_ci[0], fw_ci[1]],
                "fineweb_chunks_improved": fw_ci[2],
                "fineweb_top1": rfw["top1_acc"],
                "wt2_ppl": rwt["ppl"],
                "wt2_dppl": dwt,
                "wt2_ci95": [wt_ci[0], wt_ci[1]],
                "wt2_chunks_improved": wt_ci[2],
                "wt2_top1": rwt["top1_acc"],
            }
        )

    restore()
    with open(RESULTS_OUT, "w", encoding="utf-8") as f:
        json.dump(
            {
                "checkpoint": str(ckpt_path),
                "checkpoint_sha256": ckpt_sha,
                "k_norms": k_norms,
                "alpha_k8_matched_k15": alpha_k8_matched_k15,
                "results": rows,
            },
            f,
            indent=2,
        )
    print(f"\nSaved Experiment D results to: {RESULTS_OUT.resolve()}", flush=True)


if __name__ == "__main__":
    main()
