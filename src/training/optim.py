from math import cos, pi

from torch import nn
from torch.optim import AdamW

from src.config import Training


def build_optimizer(predictor: nn.Module, config: Training) -> AdamW:
    """Apply weight decay only to trainable non-bias tensors with multiple axes."""
    decay, excluded = [], []
    for name, parameter in predictor.named_parameters():
        if parameter.requires_grad:
            group = excluded if name.endswith("bias") or parameter.ndim == 1 else decay
            group.append(parameter)
    return AdamW(
        [{"params": decay}, {"params": excluded, "weight_decay": 0.0}],
        lr=config.learning_rate.start,
        weight_decay=config.weight_decay.start,
    )


def _cosine(start: float, final: float, progress: float) -> float:
    """Interpolate between two endpoints over a half cosine."""
    return final + (start - final) * (1 + cos(pi * progress)) / 2


def update_schedules(
    optimizer: AdamW, config: Training, step: int, steps_per_epoch: int
) -> None:
    """Set both schedules from the one-based iteration, including after resume."""
    total = config.num_epochs * steps_per_epoch
    if not 1 <= step <= total:
        raise ValueError("Iteration outside the configured schedule")
    lr = config.learning_rate
    wd = config.weight_decay
    warmup = lr.warmup_epochs * steps_per_epoch
    if step <= warmup:
        rate = lr.start + (lr.peak - lr.start) * step / warmup
    else:
        rate = _cosine(lr.peak, lr.final, (step - warmup) / (total - warmup))

    for group in optimizer.param_groups:
        group["lr"] = rate
    optimizer.param_groups[0]["weight_decay"] = _cosine(wd.start, wd.final, step / total)
