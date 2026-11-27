"""Experiment C4: Matched 16K-token WikiText-2 Evaluation (0.5-BPW vs. Dense FP16).

Evaluates the immutable 0.5-BPW LittleBit-2 Qwen2.5-0.5B checkpoint on the EXACT
same 64 held-out WikiText-2 test chunks (256 tokens each = 16,384 tokens) used in
Experiment C3 for Dense FP16, and computes:
  - Token-weighted aggregate PPL, ΔPPL, Relative %ΔPPL, and Top-1 Accuracy
  - 1,000-resample paired bootstrap 95% CI on ΔPPL across the 64 chunks
  - Difference-in-Differences D = ΔPPL_Q - ΔPPL_FP16 and Relative DiD (%)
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
from tinybit.surgeon import load_packed_hf_model

CHECKPOINT = ROOT / "checkpoints" / "qwen2.5-0.5b-littlebit2-0.5bpw.pt"
RESULTS_OUT = Path("experiment_c4_matched_16k.json")
MODEL_ID = "Qwen/Qwen2.5-0.5B"


def find_checkpoint() -> Path:
    if len(sys.argv) > 1:
        p = Path(sys.argv[1])
        if p.exists():
            return p
    direct = [
        Path("qwen2.5-0.5b-littlebit2-0.5bpw.pt"),
        Path("/kaggle/working/qwen2.5-0.5b-littlebit2-0.5bpw.pt"),
        CHECKPOINT,
    ]
    for p in direct:
        if p.exists():
            return p
    kaggle_in = Path("/kaggle/input")
    if kaggle_in.exists():
        matches = list(kaggle_in.rglob("*littlebit2*.pt"))
        if matches:
            return matches[0]
    raise FileNotFoundError(
        "Could not find qwen2.5-0.5b-littlebit2-0.5bpw.pt in /kaggle/input, /kaggle/working, or checkpoints/. "
        "Pass the path as an argument or upload it as a Kaggle Dataset."
    )

# Exact Dense FP16 WT2 64-chunk results recorded from Experiment C3 (Kaggle GPU)
DENSE_WT2_REF = {
    "Baseline":      {"ppl": 19.96, "dppl": 0.00, "top1": 0.4364, "impr": 0},
    "k1_x0.3":       {"ppl": 20.89, "dppl": 0.93, "top1": 0.4312, "impr": 2},
    "k8_x0.3":       {"ppl": 20.21, "dppl": 0.25, "top1": 0.4349, "impr": 12},
    "k18_x0.3":      {"ppl": 21.22, "dppl": 1.26, "top1": 0.4290, "impr": 2},
    "k018_x0.3":     {"ppl": 22.01, "dppl": 2.05, "top1": 0.4235, "impr": 0},
    "k2_x0.3_ctrl":  {"ppl": 20.27, "dppl": 0.31, "top1": 0.4352, "impr": 12},
    "k23_x0.3_ctrl": {"ppl": 21.79, "dppl": 1.83, "top1": 0.4236, "impr": 1},
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@torch.no_grad()
def eval_wt2_batched(model, chunk_tensor: torch.Tensor, device: torch.device, batch_size: int = 8) -> Dict:
    """Evaluate [N, T] chunk tensor in mini-batches, recording exact per-chunk stats."""
    N, T = chunk_tensor.shape
    items = []
    total_nll = 0.0
    total_tok = 0
    total_cor = 0

    for start in range(0, N, batch_size):
        batch = chunk_tensor[start : start + batch_size].to(device)  # [B, T]
        logits = model(input_ids=batch).logits.float()
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = batch[:, 1:].contiguous()

        for b in range(batch.shape[0]):
            fl = shift_logits[b]
            fy = shift_labels[b]
            nll = F.cross_entropy(fl, fy, reduction="sum").item()
            nt = int(fy.numel())
            nc = int((fl.argmax(dim=-1) == fy).sum().item())
            items.append({"nll_sum": nll, "n_tokens": nt, "ppl": math.exp(nll / nt)})
            total_nll += nll
            total_tok += nt
            total_cor += nc

    return {
        "ppl": math.exp(total_nll / total_tok),
        "nll": total_nll / total_tok,
        "top1_acc": total_cor / total_tok,
        "n_tokens": total_tok,
        "items": items,
    }


def paired_bootstrap_ci(
    base_items: List[Dict],
    edit_items: List[Dict],
    n_boot: int = 1000,
    seed: int = 42,
) -> Tuple[float, float, int]:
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
    ckpt_path = find_checkpoint()
    print(f"Loading immutable 0.5-BPW checkpoint on {device} ({dtype}): {ckpt_path}", flush=True)
    model, tokenizer, n_layers = load_packed_hf_model(
        MODEL_ID, str(ckpt_path), device=str(device), dtype=dtype
    )
    print(f"Loaded {n_layers} packed linear projections in {time.time() - t0:.1f}s", flush=True)

    # Exact same 64 WikiText-2 test chunks as Experiment C3
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    wt2_text = "\n\n".join(x for x in ds["text"] if x.strip())
    wt2_ids = tokenizer(wt2_text, return_tensors="pt").input_ids[0]
    seq_len = 256
    max_chunks = 64
    chunks = torch.stack(
        [
            wt2_ids[i : i + seq_len]
            for i in range(0, min(len(wt2_ids) - seq_len, max_chunks * seq_len), seq_len)
        ]
    )
    print(f"Evaluating on {chunks.shape[0]} WikiText-2 chunks x {seq_len} tokens ({chunks.numel()} tokens)\n", flush=True)

    k_layers = {
        idx: dict(model.named_modules())[f"model.layers.{idx}.self_attn.k_proj"]
        for idx in range(24)
    }
    orig_k_l = {idx: mod.l.data.clone() for idx, mod in k_layers.items()}

    def restore():
        for idx, mod in k_layers.items():
            mod.l.data.copy_(orig_k_l[idx])

    conditions = [
        ("Baseline", [], 1.0),
        ("k1_x0.3", [1], 0.3),
        ("k8_x0.3", [8], 0.3),
        ("k18_x0.3", [1, 8], 0.3),
        ("k018_x0.3", [0, 1, 8], 0.3),
        ("k2_x0.3_ctrl", [2], 0.3),
        ("k23_x0.3_ctrl", [2, 3], 0.3),
    ]

    header = (
        f"{'Condition':15s} | {'Q PPL':>7s} {'Q dPPL':>8s} {'Q 95% Boot CI':>18s} "
        f"{'Q Impr':>6s} {'Q Top1%':>7s} | {'FP16 dPPL':>9s} {'DiD (D)':>9s} {'Rel DiD%':>8s}"
    )
    print(header, flush=True)
    print("-" * len(header), flush=True)

    ckpt_sha = sha256_file(ckpt_path)
    base_res = None
    results = []

    for name, indices, scale in conditions:
        restore()
        for idx in indices:
            k_layers[idx].l.data *= scale

        res = eval_wt2_batched(model, chunks, device=device, batch_size=8)
        if base_res is None:
            base_res = res
            ci_lo, ci_hi, imp = 0.0, 0.0, 0
        else:
            ci_lo, ci_hi, imp = paired_bootstrap_ci(base_res["items"], res["items"])

        q_dppl = res["ppl"] - base_res["ppl"]
        q_rel = 100.0 * q_dppl / base_res["ppl"]
        ref = DENSE_WT2_REF[name]
        f_dppl = ref["dppl"]
        f_rel = 100.0 * f_dppl / DENSE_WT2_REF["Baseline"]["ppl"]
        did = q_dppl - f_dppl
        rel_did = q_rel - f_rel

        ci_str = f"[{ci_lo:+7.2f}, {ci_hi:+7.2f}]" if indices else "         —        "
        imp_str = f"{imp:2d}/64" if indices else "   —  "
        print(
            f"{name:15s} | {res['ppl']:7.2f} {q_dppl:+8.2f} {ci_str:>18s} "
            f"{imp_str:>6s} {100*res['top1_acc']:6.2f}% | {f_dppl:+9.2f} {did:+9.2f} {rel_did:+7.2f}%",
            flush=True,
        )

        results.append(
            {
                "condition": name,
                "layers": indices,
                "scale": scale,
                "quant_ppl": res["ppl"],
                "quant_dppl": q_dppl,
                "quant_rel_pct": q_rel,
                "quant_boot_ci_95": [ci_lo, ci_hi],
                "quant_chunks_improved": imp,
                "quant_top1": res["top1_acc"],
                "dense_ppl": ref["ppl"],
                "dense_dppl": f_dppl,
                "dense_rel_pct": f_rel,
                "did_ppl": did,
                "did_rel_pct": rel_did,
            }
        )

    restore()
    RESULTS_OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_OUT, "w", encoding="utf-8") as f:
        json.dump(
            {
                "checkpoint": str(ckpt_path),
                "checkpoint_sha256": ckpt_sha,
                "dataset": "Salesforce/wikitext (wikitext-2-raw-v1, test, 64x256=16384 tokens)",
                "results": results,
            },
            f,
            indent=2,
        )
    print(f"\nSaved Experiment C4 matched 16K-token results to: {RESULTS_OUT}", flush=True)


if __name__ == "__main__":
    main()
