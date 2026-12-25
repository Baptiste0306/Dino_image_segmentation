"""Phase 2: train a student ViT to reproduce the frozen DINOv3 on normal images."""
import random
from pathlib import Path
from time import perf_counter

import torch
import yaml
from torch import Tensor
from torch.nn import functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.config import Config, Distillation, load_config
from src.data.dataset import build_dataloaders
from src.models.dinov3_encoder import DINOv3Encoder
from src.models.student import Student
from src.training.optim import build_optimizer, update_schedules
from src.training.train import (
    Metrics, _peak_memory, _precision, _split_digest, _write_metrics, build_encoder, save_checkpoint,
)


def build_student(config: Config, teacher_dim: int, settings: Distillation | None = None) -> Student:
    """Create the student on the same device as the teacher would use."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    student = Student(teacher_dim, config.grid_size, config.mask.patch_size,
                      settings or config.distillation)
    return student.to(device)


def distill_loss(
    encoder: DINOv3Encoder, student: Student, images: Tensor, dtype: torch.dtype
) -> Tensor:
    """MSE between student and teacher, averaged over patches and channels."""
    device = next(student.parameters()).device
    images = images.to(device, non_blocking=True)
    with torch.autocast(device.type, dtype=dtype, enabled=dtype != torch.float32):
        targets = encoder(images)  # frozen teacher, no gradient
        predictions = student(images)
    loss = F.mse_loss(predictions.float(), targets.float())
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite distillation loss")
    return loss


def _train_epoch(
    encoder: DINOv3Encoder, student: Student, loader: DataLoader, optimizer: AdamW,
    scaler: torch.amp.GradScaler, settings: Distillation, dtype: torch.dtype, step: int,
) -> float:
    """One pass over the normal training images. The JEPA masks are ignored."""
    student.train()
    total = 0.0
    for step, (images, _, _) in enumerate(tqdm(loader, desc="Train", leave=False), step + 1):
        update_schedules(optimizer, settings, step, len(loader))
        optimizer.zero_grad(set_to_none=True)
        loss = distill_loss(encoder, student, images, dtype)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total += loss.item() * len(images)
    return total / len(loader.dataset)


@torch.no_grad()
def _validate(encoder: DINOv3Encoder, student: Student, loader: DataLoader, dtype: torch.dtype) -> float:
    """Loss on the normal validation images, used to select the best epoch."""
    student.eval()
    total = 0.0
    for images, _, _ in tqdm(loader, desc="Validation", leave=False):
        total += distill_loss(encoder, student, images, dtype).item() * len(images)
    return total / len(loader.dataset)


def distill(
    experiment_dir: str | Path, data_dir: str | Path,
    settings: Distillation | None = None, resume: bool = False,
) -> list[Metrics]:
    """Train the student inside an existing phase 1 experiment, in <experiment>/student/."""
    experiment = Path(experiment_dir)
    folder = experiment / "student"
    last, best = folder / "last_student.pt", folder / "best_student.pt"
    if not resume and (last.exists() or best.exists()):
        raise FileExistsError("A student already exists: pass resume=True or remove student/")
    if resume and not last.exists():
        raise FileNotFoundError(last)
    folder.mkdir(exist_ok=True)

    config = load_config(experiment / "config.yaml")
    if settings is not None:
        config.distillation = settings
    cfg = config.distillation
    # Same split as phase 1, so the evaluation can check both models against one digest.
    phase1 = torch.load(experiment / "best_checkpoint.pt", map_location="cpu", weights_only=True)
    loader_config = config.model_copy(deep=True)
    loader_config.training.batch_size = cfg.batch_size
    random.seed(config.training.seed)
    torch.manual_seed(config.training.seed)
    training, validation = build_dataloaders(loader_config, data_dir)
    digest = _split_digest(training, validation)
    if digest != phase1["split_digest"]:
        raise ValueError("The training/validation split differs from the phase 1 checkpoint")
    del phase1

    encoder = build_encoder(config)
    student = build_student(config, encoder.output_dim)
    optimizer = build_optimizer(student, cfg)
    dtype = _precision(config)
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    history: list[Metrics] = []
    step, best_loss = 0, float("inf")
    if resume:
        state = torch.load(last, map_location="cpu", weights_only=True)
        if state["distillation"] != cfg.model_dump() or state["split_digest"] != digest:
            raise ValueError("Resume requires the same distillation settings and split")
        student.load_state_dict(state["student"])
        optimizer.load_state_dict(state["optimizer"])
        if scaler.is_enabled() and state["scaler"]:
            scaler.load_state_dict(state["scaler"])
        training.generator.set_state(state["loader_rng"])
        history, step, best_loss = state["history"], state["global_step"], state["best_validation_loss"]
        del state

    (folder / "distillation.yaml").write_text(yaml.safe_dump(cfg.model_dump(), sort_keys=False),
                                              encoding="utf-8")
    parameters = sum(p.numel() for p in student.parameters())
    print(f"Student: {parameters / 1e6:.1f} M parameters")
    for epoch in range(len(history) + 1, cfg.num_epochs + 1):
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        train_loss = _train_epoch(encoder, student, training, optimizer, scaler, cfg, dtype, step)
        train_seconds = perf_counter() - start
        step += len(training)
        val_loss = _validate(encoder, student, validation, dtype)
        improved = val_loss < best_loss
        best_loss = min(best_loss, val_loss)
        history.append({
            "epoch": epoch, "train_loss": train_loss, "validation_loss": val_loss,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "seconds": perf_counter() - start,
            "images_per_second": len(training.dataset) / train_seconds,
            "peak_gpu_mib": _peak_memory(),
        })
        state = {
            "epoch": epoch, "global_step": step, "best_validation_loss": best_loss,
            "distillation": cfg.model_dump(), "backbone": config.encoder.model_name,
            "split_digest": digest, "parameters": parameters,
            "student": student.state_dict(), "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(), "history": history,
            "loader_rng": training.generator.get_state(),
        }
        save_checkpoint(last, state)
        if improved:
            save_checkpoint(best, state)
        _write_metrics(folder, history, ylabel="MSE loss")
        print(f"Epoch {epoch}/{cfg.num_epochs} | train {train_loss:.4f} | validation {val_loss:.4f}")
    return history
