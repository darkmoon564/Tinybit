"""Experiment C3: Dense FP16 vs. 0.5-BPW Quantized comparison on identical k_proj edits.

Answers the core scientific question:
  Does `k_proj(0, 1, 8) x 0.3` specifically repair ultra-low-bit quantization damage
  (hurting Dense FP16 while helping 0.5-BPW), or is it a generic base-model steering effect?

Evaluates on BOTH:
  1. 24-passage multi-domain benchmark (Science, General, Math, Code)
  2. Held-out WikiText-2 test set (64 chunks x 256 tokens = 16,384 tokens)
     with 1,000-resample paired bootstrap 95% CIs.
"""

from __future__ import annotations

import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tinybit.layers import LittleBitLinear
from tinybit.surgeon import load_packed_hf_model
from scripts.experiment_c_controls import EVAL_DOMAINS

MODEL_ID = "Qwen/Qwen2.5-0.5B"


def find_checkpoint() -> Optional[Path]:
    candidates = [
        Path("qwen2.5-0.5b-littlebit2-0.5bpw.pt"),
        Path("/kaggle/working/qwen2.5-0.5b-littlebit2-0.5bpw.pt"),
        ROOT / "checkpoints" / "qwen2.5-0.5b-littlebit2-0.5bpw.pt",
    ]
    for c in candidates:
        if c.exists():
            return c
    return None


@torch.no_grad()
def eval_chunks_per_item(
    model,
    chunks: List[Tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
) -> Dict:
    """Evaluate a list of (input_ids [1, T], attention_mask [1, T]) chunks."""
    items = []
    total_nll = 0.0
    total_tok = 0
    total_cor = 0

    for input_ids, attention_mask in chunks:
        ids = input_ids.to(device)
        mask = attention_mask.to(device)
        logits = model(input_ids=ids, attention_mask=mask).logits.float()
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = ids[:, 1:].contiguous()
        shift_mask = mask[:, 1:].contiguous().bool()

        fl = shift_logits[shift_mask]
        fy = shift_labels[shift_mask]
        nll = F.cross_entropy(fl, fy, reduction="sum").item()
        nt = int(fy.numel())
        nc = int((fl.argmax(dim=-1) == fy).sum().item())
        items.append({"nll_sum": nll, "n_tokens": nt, "ppl": math.exp(nll / max(nt, 1))})
        total_nll += nll
        total_tok += nt
        total_cor += nc

    return {
        "ppl": math.exp(total_nll / max(total_tok, 1)),
        "top1_acc": total_cor / max(total_tok, 1),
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


def run_suite(
    label: str,
    model,
    is_littlebit: bool,
    chunks_24: List[Tuple[torch.Tensor, torch.Tensor]],
    chunks_wt2: List[Tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
) -> List[Dict]:
    print(f"\n==================== {label} ====================", flush=True)

    # Snapshot k_proj parameters (l for LittleBitLinear, weight for dense nn.Linear)
    k_mods = {
        idx: dict(model.named_modules())[f"model.layers.{idx}.self_attn.k_proj"]
        for idx in range(24)
    }
    orig_params = {}
    for idx, mod in k_mods.items():
        if is_littlebit:
            assert isinstance(mod, LittleBitLinear)
            orig_params[idx] = mod.l.data.clone()
        else:
            orig_params[idx] = mod.weight.data.clone()

    def restore():
        for idx, mod in k_mods.items():
            if is_littlebit:
                mod.l.data.copy_(orig_params[idx])
            else:
                mod.weight.data.copy_(orig_params[idx])

    def apply_scale(indices: List[int], scale: float):
        for idx in indices:
            mod = k_mods[idx]
            if is_littlebit:
                mod.l.data *= scale
            else:
                mod.weight.data *= scale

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
        f"{'Condition':15s} | "
        f"{'24-P PPL':>8s} {'dPPL':>7s} {'Top1%':>6s} | "
        f"{'WT2 PPL':>8s} {'dPPL':>8s} {'WT2 95% Boot CI':>18s} {'Impr':>6s} {'Top1%':>6s}"
    )
    print(header, flush=True)
    print("-" * len(header), flush=True)

    base_24 = None
    base_wt2 = None
    rows = []

    for name, indices, scale in conditions:
        restore()
        if indices:
            apply_scale(indices, scale)

        r24 = eval_chunks_per_item(model, chunks_24, device)
        rwt = eval_chunks_per_item(model, chunks_wt2, device)

        if base_24 is None:
            base_24, base_wt2 = r24, rwt
            ci_lo, ci_hi, imp = 0.0, 0.0, 0
        else:
            ci_lo, ci_hi, imp = paired_bootstrap_ci(base_wt2["items"], rwt["items"])

        d24 = r24["ppl"] - base_24["ppl"]
        dwt = rwt["ppl"] - base_wt2["ppl"]
        ci_str = f"[{ci_lo:+7.2f}, {ci_hi:+7.2f}]" if indices else "         —        "
        imp_str = f"{imp:2d}/{len(chunks_wt2)}" if indices else "   —  "

        print(
            f"{name:15s} | "
            f"{r24['ppl']:8.2f} {d24:+7.2f} {100*r24['top1_acc']:5.2f}% | "
            f"{rwt['ppl']:8.2f} {dwt:+8.2f} {ci_str:>18s} {imp_str:>6s} {100*rwt['top1_acc']:5.2f}%",
            flush=True,
        )
        rows.append(
            {
                "condition": name,
                "layers": indices,
                "scale": scale,
                "eval24_ppl": r24["ppl"],
                "eval24_dppl": d24,
                "eval24_top1": r24["top1_acc"],
                "wt2_ppl": rwt["ppl"],
                "wt2_dppl": dwt,
                "wt2_boot_ci_95": [ci_lo, ci_hi],
                "wt2_chunks_improved": imp,
                "wt2_total_chunks": len(chunks_wt2),
                "wt2_top1": rwt["top1_acc"],
            }
        )

    restore()
    return rows


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    if device.type == "cpu":
        dtype = torch.float32
    print(f"Running Experiment C3 on device={device}, dtype={dtype}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 1. Build 24-passage multi-domain chunks
    chunks_24 = []
    for texts in EVAL_DOMAINS.values():
        for t in texts:
            enc = tokenizer(t, return_tensors="pt")
            chunks_24.append((enc["input_ids"], enc["attention_mask"]))

    # 2. Build 64 held-out WikiText-2 test chunks (256 tokens each = 16,384 tokens)
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    wt2_text = "\n\n".join(x for x in ds["text"] if x.strip())
    wt2_ids = tokenizer(wt2_text, return_tensors="pt").input_ids[0]
    seq_len = 256
    max_chunks = 64
    chunks_wt2 = [
        (wt2_ids[i : i + seq_len].unsqueeze(0), torch.ones(1, seq_len, dtype=torch.long))
        for i in range(0, min(len(wt2_ids) - seq_len, max_chunks * seq_len), seq_len)
    ]
    print(f"Prepared {len(chunks_24)} multi-domain passages + {len(chunks_wt2)} WikiText-2 chunks ({len(chunks_wt2)*seq_len} tokens)", flush=True)

    output = {"device": str(device), "model_id": MODEL_ID}

    # Run Suite 1: Dense FP16/BF16 Qwen2.5-0.5B
    dense = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=dtype).to(device)
    dense.eval()
    output["dense"] = run_suite("DENSE FP16 Qwen2.5-0.5B", dense, False, chunks_24, chunks_wt2, device)
    del dense
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Run Suite 2: Packed 0.5-BPW LittleBit-2 checkpoint (if found)
    ckpt = find_checkpoint()
    if ckpt is not None:
        print(f"\nFound packed 0.5-BPW checkpoint: {ckpt}", flush=True)
        qmodel, _, _ = load_packed_hf_model(MODEL_ID, str(ckpt), device=str(device), dtype=dtype)
        output["quantized_0.5bpw"] = run_suite(
            "QUANTIZED 0.5-BPW LittleBit-2 Qwen2.5-0.5B", qmodel, True, chunks_24, chunks_wt2, device
        )
    else:
        print("\n[Note] Packed 0.5-BPW checkpoint not found in working dir — ran Dense control only.", flush=True)

    out_path = Path("experiment_c3_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved Experiment C3 results to: {out_path.resolve()}", flush=True)


if __name__ == "__main__":
    main()
