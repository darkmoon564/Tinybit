"""Experiment C: Controlled validation of the early k_proj surgical intervention
on the immutable 0.5-BPW LittleBit-2 Qwen2.5-0.5B checkpoint.

Tests:
  - Baseline (unmodified)
  - C1: k_proj(0, 1, 8) x 0.3
  - C2: k_proj(0, 1, 8) x 0.1
  - C3: k_proj(0, 1, 8) x 0.0
  - C4: Only k_proj(0) x 0.3 and x 0.0
  - C5: Only k_proj(1, 8) x 0.3 and x 0.0
  - C6: 3 independent random triples of k_proj layers (excluding {0, 1, 8}) x 0.3 and x 0.0

Evaluates deterministically across 24 held-out passages spanning 4 domains
(Science, History/General, Math/Logic, Code/Tech) tracking:
  - Overall PPL + Per-domain PPL
  - Next-token Top-1 Accuracy
Saves reproducible JSON results & patch specs without modifying the checkpoint.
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

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tinybit.layers import LittleBitLinear
from tinybit.surgeon import load_packed_hf_model

CHECKPOINT = ROOT / "checkpoints" / "qwen2.5-0.5b-littlebit2-0.5bpw.pt"
RESULTS_OUT = ROOT / "results" / "experiment_c_results.json"
PATCHES_DIR = ROOT / "patches"
MODEL_ID = "Qwen/Qwen2.5-0.5B"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

# 24 diverse held-out passages across 4 domains (6 per domain)
EVAL_DOMAINS: Dict[str, List[str]] = {
    "science": [
        "Water boils at 100 degrees Celsius at standard atmospheric pressure and freezes at 0 degrees Celsius.",
        "Photosynthesis is the process by which green plants convert sunlight, carbon dioxide, and water into glucose and oxygen.",
        "DNA consists of two complementary strands wound into a double helix, encoded by four nucleotide bases: adenine, thymine, cytosine, and guanine.",
        "Gravity is a fundamental force of nature that attracts objects with mass toward one another across space.",
        "Electrons carry a negative electric charge and orbit the positively charged nucleus of an atom.",
        "The speed of light in a vacuum is approximately 299,792 kilometers per second.",
    ],
    "general": [
        "The capital of France is Paris, which is famous for the Eiffel Tower and the Louvre Museum.",
        "In 1969, NASA's Apollo 11 mission successfully landed the first humans on the Moon.",
        "The Amazon rainforest is the largest tropical rainforest in the world, spanning much of South America.",
        "William Shakespeare wrote many famous plays, including Hamlet, Macbeth, and Romeo and Juliet.",
        "Mount Everest, located in the Himalayas on the border of Nepal and Tibet, is Earth's highest mountain above sea level.",
        "The Renaissance was a period of cultural, artistic, and scientific rebirth in Europe beginning in the fourteenth century.",
    ],
    "math": [
        "In mathematics, the Pythagorean theorem states that in a right triangle, the square of the hypotenuse equals the sum of the squares of the other two sides.",
        "Question: What is 15 + 27? Answer: 15 + 27 = 42.",
        "A prime number is a natural number greater than 1 that has no positive divisors other than 1 and itself.",
        "The area of a circle is calculated by multiplying pi by the square of its radius.",
        "If a train travels at 60 kilometers per hour for 3 hours, it covers a total distance of 180 kilometers.",
        "The derivative of x squared with respect to x is 2x, representing the slope of the tangent line.",
    ],
    "code": [
        "In Python, a list comprehension provides a concise way to create lists from existing iterables using square brackets.",
        "Binary search finds the position of a target value within a sorted array in logarithmic time complexity.",
        "A hash table maps keys to values using a hash function to compute an index into an array of buckets.",
        "HTTP status code 404 indicates that the server could not find the requested resource at the given URL.",
        "Recursion occurs when a function calls itself directly or indirectly until it reaches a base case.",
        "Git is a distributed version control system that tracks changes in source code during software development.",
    ],
}


@torch.no_grad()
def evaluate_batched(
    model,
    domain_batches: Dict[str, Tuple[torch.Tensor, torch.Tensor]],
) -> Dict[str, float]:
    """Compute exact token-weighted PPL and Next-Token Top-1 Accuracy per domain and overall."""
    total_nll = 0.0
    total_tokens = 0
    total_correct = 0
    domain_ppls: Dict[str, float] = {}
    domain_accs: Dict[str, float] = {}

    for domain, (input_ids, attention_mask) in domain_batches.items():
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits.float()
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = input_ids[:, 1:].contiguous()
        shift_mask = attention_mask[:, 1:].contiguous().bool()

        # Token-level cross-entropy on non-padding tokens
        vocab = shift_logits.size(-1)
        flat_logits = shift_logits.view(-1, vocab)[shift_mask.view(-1)]
        flat_labels = shift_labels.view(-1)[shift_mask.view(-1)]

        loss_sum = F.cross_entropy(flat_logits, flat_labels, reduction="sum").item()
        n_tok = int(flat_labels.numel())
        n_correct = int((flat_logits.argmax(dim=-1) == flat_labels).sum().item())

        domain_ppls[domain] = math.exp(loss_sum / max(n_tok, 1))
        domain_accs[domain] = n_correct / max(n_tok, 1)
        total_nll += loss_sum
        total_tokens += n_tok
        total_correct += n_correct

    return {
        "ppl": math.exp(total_nll / max(total_tokens, 1)),
        "top1_acc": total_correct / max(total_tokens, 1),
        "n_tokens": total_tokens,
        "domain_ppl": domain_ppls,
        "domain_acc": domain_accs,
    }


def main():
    t0 = time.time()
    print(f"Loading immutable packed checkpoint: {CHECKPOINT}", flush=True)
    model, tokenizer, n_layers = load_packed_hf_model(
        MODEL_ID, str(CHECKPOINT), device="cpu", dtype=torch.float32
    )
    print(f"Loaded {n_layers} packed linear projections in {time.time() - t0:.1f}s\n", flush=True)

    # Pre-tokenize each domain into a single padded batch (fast vectorized CPU eval)
    tokenizer.padding_side = "right"
    domain_batches: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    for domain, texts in EVAL_DOMAINS.items():
        enc = tokenizer(texts, return_tensors="pt", padding=True)
        domain_batches[domain] = (enc["input_ids"], enc["attention_mask"])

    # Snapshot original l scales of all k_proj layers
    k_layers: Dict[int, LittleBitLinear] = {}
    orig_k_l: Dict[int, torch.Tensor] = {}
    for idx in range(24):
        name = f"model.layers.{idx}.self_attn.k_proj"
        mod = dict(model.named_modules())[name]
        assert isinstance(mod, LittleBitLinear)
        k_layers[idx] = mod
        orig_k_l[idx] = mod.l.data.clone()

    def restore():
        for idx, mod in k_layers.items():
            mod.l.data.copy_(orig_k_l[idx])

    # Build deterministic random controls (3 independent triples excluding {0, 1, 8})
    pool = [i for i in range(24) if i not in (0, 1, 8)]
    rand_triples = []
    for seed in (101, 202, 303):
        rng = random.Random(seed)
        rand_triples.append((seed, sorted(rng.sample(pool, 3))))

    # C7: Matched-magnitude control — pick 3 k_proj layers (excluding {0, 1, 8})
    # whose reconstructed weight Frobenius norms best match layers {0, 1, 8}
    k_norms = {idx: float(k_layers[idx].reconstruct_weight().float().norm().item()) for idx in range(24)}
    target_mean_norm = sum(k_norms[i] for i in (0, 1, 8)) / 3.0
    matched_triple = sorted(
        sorted(pool, key=lambda i: abs(k_norms[i] - target_mean_norm))[:3]
    )
    print(
        f"Target k_proj(0,1,8) mean ||W||_F = {target_mean_norm:.3f} | "
        f"C7 matched triple = {matched_triple} (mean = {sum(k_norms[i] for i in matched_triple)/3:.3f})\n",
        flush=True,
    )

    ckpt_sha256 = sha256_file(CHECKPOINT)

    experiments = [
        ("Baseline", [], 1.0),
        ("C1_k018_x0.3", [0, 1, 8], 0.3),
        ("C2_k018_x0.1", [0, 1, 8], 0.1),
        ("C3_k018_x0.0", [0, 1, 8], 0.0),
        ("C4a_k0_x0.3", [0], 0.3),
        ("C4b_k0_x0.0", [0], 0.0),
        ("C5a_k18_x0.3", [1, 8], 0.3),
        ("C5b_k18_x0.0", [1, 8], 0.0),
        (f"C7_matched_{matched_triple}_x0.3", matched_triple, 0.3),
        (f"C7_matched_{matched_triple}_x0.0", matched_triple, 0.0),
    ]
    for seed, triple in rand_triples:
        tag = f"C6_rand{seed}_{triple}"
        experiments.append((f"{tag}_x0.3", triple, 0.3))
        experiments.append((f"{tag}_x0.0", triple, 0.0))

    results = []
    base_ppl = None
    base_acc = None

    header = f"{'Experiment':36s} | {'PPL':>8s} | {'dPPL':>8s} | {'Top1%':>6s} | {'Sci':>7s} {'Gen':>7s} {'Math':>7s} {'Code':>7s}"
    print(header, flush=True)
    print("-" * len(header), flush=True)

    PATCHES_DIR.mkdir(parents=True, exist_ok=True)

    for exp_name, layer_indices, scale in experiments:
        restore()
        for idx in layer_indices:
            k_layers[idx].l.data *= scale

        metrics = evaluate_batched(model, domain_batches)
        if base_ppl is None:
            base_ppl = metrics["ppl"]
            base_acc = metrics["top1_acc"]

        dppl = metrics["ppl"] - base_ppl
        dp = metrics["domain_ppl"]
        print(
            f"{exp_name:36s} | {metrics['ppl']:8.2f} | {dppl:+8.2f} | "
            f"{100.0 * metrics['top1_acc']:5.2f}% | "
            f"{dp['science']:7.1f} {dp['general']:7.1f} {dp['math']:7.1f} {dp['code']:7.1f}",
            flush=True,
        )

        # Save declarative JSON patch for every non-baseline intervention
        patch_spec = {
            "experiment": exp_name,
            "base_checkpoint": CHECKPOINT.name,
            "base_checkpoint_sha256": ckpt_sha256,
            "operation": "scale_latent_vector",
            "targets": [
                {"module": f"model.layers.{idx}.self_attn.k_proj", "parameter": "l"}
                for idx in layer_indices
            ],
            "factor": scale,
            "training_steps": 0,
            "optimizer": None,
        }
        if layer_indices:
            safe_name = exp_name.replace("[", "").replace("]", "").replace(", ", "_")
            with open(PATCHES_DIR / f"{safe_name}.json", "w", encoding="utf-8") as pf:
                json.dump(patch_spec, pf, indent=2)

        results.append(
            {
                "name": exp_name,
                "k_proj_layers": layer_indices,
                "scale": scale,
                "ppl": metrics["ppl"],
                "delta_ppl": dppl,
                "top1_acc": metrics["top1_acc"],
                "delta_top1_acc": metrics["top1_acc"] - base_acc,
                "domain_ppl": dp,
                "domain_acc": metrics["domain_acc"],
            }
        )

    restore()
    RESULTS_OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_OUT, "w", encoding="utf-8") as f:
        json.dump(
            {
                "checkpoint": str(CHECKPOINT),
                "checkpoint_sha256": ckpt_sha256,
                "k_proj_frobenius_norms": k_norms,
                "results": results,
            },
            f,
            indent=2,
        )
    print(f"\nSaved full Experiment C results to: {RESULTS_OUT}", flush=True)
    print(f"Saved declarative JSON patches to: {PATCHES_DIR}", flush=True)


if __name__ == "__main__":
    main()
