"""Quantization-Aware Training (QAT) with Teacher-Student Knowledge Distillation.

Lets a larger, accurate open-weight teacher model guide the optimization of the
compressed LittleBit-2 student's latent weights and multi-scale factors via
KL-divergence on softened logits + standard next-token cross-entropy loss.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import LittleBitLinear


@dataclass
class DistillationConfig:
    lr_latent: float = 2e-4
    lr_scale: float = 1e-3
    lr_other: float = 5e-5
    weight_decay: float = 0.0
    temperature: float = 2.0
    kl_alpha: float = 0.7  # Weight on teacher KL loss; (1 - alpha) on CE loss
    grad_accum_steps: int = 1
    max_grad_norm: float = 1.0
    max_steps: int = 500
    warmup_steps: int = 25
    log_every: int = 20
    use_amp: bool = True
    amp_dtype: torch.dtype = torch.bfloat16


def _extract_logits(output) -> torch.Tensor:
    """Support both Hugging Face CausalLMOutput (.logits) and raw Tensor outputs."""
    if hasattr(output, "logits"):
        return output.logits
    if isinstance(output, tuple):
        return output[0]
    return output


def distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: Optional[torch.Tensor],
    labels: Optional[torch.Tensor] = None,
    temperature: float = 2.0,
    kl_alpha: float = 0.7,
    ignore_index: int = -100,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute combined Knowledge Distillation (KL) + Cross-Entropy loss.

    Expects causal LM logits of shape [B, T, V] and labels of shape [B, T]
    (automatically shifts by 1 token when labels are provided).
    """
    metrics: Dict[str, float] = {}
    ce_loss: Optional[torch.Tensor] = None
    kl_loss: Optional[torch.Tensor] = None

    if labels is not None:
        shift_logits = student_logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()
        ce_loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=ignore_index,
        )
        metrics["ce"] = float(ce_loss.detach().item())

    if teacher_logits is not None:
        # Align sequence positions with next-token prediction if labels exist
        if labels is not None:
            s_log = student_logits[:, :-1, :].float()
            t_log = teacher_logits[:, :-1, :].detach().float()
            mask = (labels[:, 1:] != ignore_index)
        else:
            s_log = student_logits.float()
            t_log = teacher_logits.detach().float()
            mask = None

        t = temperature
        log_p_s = F.log_softmax(s_log / t, dim=-1)
        p_t = F.softmax(t_log / t, dim=-1)
        # Per-token KL divergence summed over vocab
        kl_per_token = F.kl_div(log_p_s, p_t, reduction="none").sum(dim=-1) * (t * t)
        if mask is not None and mask.any():
            kl_loss = kl_per_token[mask].mean()
        else:
            kl_loss = kl_per_token.mean()
        metrics["kl"] = float(kl_loss.detach().item())

    if kl_loss is not None and ce_loss is not None:
        total = kl_alpha * kl_loss + (1.0 - kl_alpha) * ce_loss
    elif kl_loss is not None:
        total = kl_loss
    elif ce_loss is not None:
        total = ce_loss
    else:
        raise ValueError("Provide at least one of `teacher_logits` or `labels`.")

    metrics["loss"] = float(total.detach().item())
    return total, metrics


def build_littlebit_param_groups(
    model: nn.Module,
    lr_latent: float = 2e-4,
    lr_scale: float = 1e-3,
    lr_other: float = 5e-5,
    weight_decay: float = 0.0,
) -> List[Dict]:
    """Separate LittleBit latent shadow weights, scale vectors, and other params."""
    latent_params, scale_params, other_params = [], [], []
    seen = set()

    for mod in model.modules():
        if isinstance(mod, LittleBitLinear):
            for p in (mod.u_latent, mod.v_latent):
                if p is not None and p.requires_grad:
                    latent_params.append(p)
                    seen.add(id(p))
            for p in (mod.h, mod.g, mod.l):
                if p is not None and p.requires_grad:
                    scale_params.append(p)
                    seen.add(id(p))

    for p in model.parameters():
        if id(p) not in seen and p.requires_grad:
            other_params.append(p)

    groups = []
    if latent_params:
        groups.append({"params": latent_params, "lr": lr_latent, "weight_decay": weight_decay})
    if scale_params:
        groups.append({"params": scale_params, "lr": lr_scale, "weight_decay": 0.0})
    if other_params:
        groups.append({"params": other_params, "lr": lr_other, "weight_decay": weight_decay})
    return groups


class QATDistillationTrainer:
    """Lightweight QAT + Teacher Distillation trainer for LittleBit-2 models."""

    def __init__(
        self,
        student: nn.Module,
        teacher: Optional[nn.Module] = None,
        config: Optional[DistillationConfig] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        self.student = student
        self.teacher = teacher
        self.config = config or DistillationConfig()
        self.device = device or next(student.parameters()).device

        if self.teacher is not None:
            self.teacher.eval()
            for p in self.teacher.parameters():
                p.requires_grad_(False)

        param_groups = build_littlebit_param_groups(
            self.student,
            lr_latent=self.config.lr_latent,
            lr_scale=self.config.lr_scale,
            lr_other=self.config.lr_other,
            weight_decay=self.config.weight_decay,
        )
        self.optimizer = torch.optim.AdamW(param_groups)
        warmup = max(0, min(self.config.warmup_steps, self.config.max_steps))
        total_steps = max(1, self.config.max_steps)

        def _lr_lambda(current_step: int) -> float:
            if warmup > 0 and current_step < warmup:
                return float(current_step + 1) / float(warmup)
            progress = float(current_step - warmup) / float(max(1, total_steps - warmup))
            return max(0.05, 0.5 * (1.0 + torch.cos(torch.tensor(progress * 3.14159265)).item()))

        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, _lr_lambda)

    def _forward_model(self, model: nn.Module, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        model_device = next(model.parameters()).device
        input_ids = batch["input_ids"].to(model_device)
        attention_mask = batch.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(model_device)
            try:
                out = model(input_ids=input_ids, attention_mask=attention_mask)
            except TypeError:
                out = model(input_ids)
        else:
            try:
                out = model(input_ids=input_ids)
            except TypeError:
                out = model(input_ids)
        return _extract_logits(out)

    def train(self, dataloader: Iterable[Dict[str, torch.Tensor]]) -> List[Dict[str, float]]:
        """Run QAT (+ optional teacher distillation) for `config.max_steps` optimizer steps."""
        self.student.train()
        cfg = self.config
        use_amp = cfg.use_amp and self.device.type == "cuda"

        history: List[Dict[str, float]] = []
        self.optimizer.zero_grad(set_to_none=True)
        step = 0
        micro_step = 0

        for batch in dataloader:
            if step >= cfg.max_steps:
                break

            labels = batch.get("labels", batch["input_ids"]).to(self.device)

            with torch.amp.autocast(device_type=self.device.type, dtype=cfg.amp_dtype, enabled=use_amp):
                student_logits = self._forward_model(self.student, batch)
                teacher_logits = None
                if self.teacher is not None:
                    with torch.no_grad():
                        teacher_logits = self._forward_model(self.teacher, batch).to(student_logits.device)

                loss, metrics = distillation_loss(
                    student_logits=student_logits,
                    teacher_logits=teacher_logits,
                    labels=labels,
                    temperature=cfg.temperature,
                    kl_alpha=cfg.kl_alpha,
                )
                scaled_loss = loss / cfg.grad_accum_steps

            scaled_loss.backward()
            micro_step += 1

            if micro_step % cfg.grad_accum_steps == 0:
                grad_norm = (
                    torch.nn.utils.clip_grad_norm_(self.student.parameters(), cfg.max_grad_norm)
                    if cfg.max_grad_norm > 0
                    else torch.tensor(0.0)
                )
                if torch.isfinite(loss) and torch.isfinite(grad_norm):
                    self.optimizer.step()
                    self.scheduler.step()
                else:
                    print(f"[warn] Skipping step {step + 1} due to non-finite loss/grad", flush=True)
                self.optimizer.zero_grad(set_to_none=True)
                step += 1

                metrics["step"] = step
                history.append(metrics)

                if cfg.log_every > 0 and (step % cfg.log_every == 0 or step == 1 or step == cfg.max_steps):
                    parts = [f"step {step:4d}/{cfg.max_steps}", f"loss={metrics['loss']:.4f}"]
                    if "kl" in metrics:
                        parts.append(f"kl={metrics['kl']:.4f}")
                    if "ce" in metrics:
                        parts.append(f"ce={metrics['ce']:.4f}")
                    print(" | ".join(parts))

        return history
