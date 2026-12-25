import csv
import hashlib
import random
from itertools import islice
from pathlib import Path
from time import perf_counter
from typing import Any

import torch
import yaml
from matplotlib.figure import Figure
from torch import Tensor
from torch.nn import functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoModel

from src.config import Config
from src.data.dataset import Batch, build_dataloaders
from src.data.multiblock import apply_masks
from src.models.dinov3_encoder import DINOv3Encoder
from src.models.predictor import JEPAPredictor
from src.training.optim import build_optimizer, update_schedules

Metrics = dict[str, int | float | None]
# Settings that do not affect the phase 1 predictor: they may differ from its checkpoint.
NOT_PHASE1 = {"evaluation", "distillation"}


def build_encoder(config: Config) -> DINOv3Encoder:
    """Load the frozen DINOv3 backbone on the available device."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone = AutoModel.from_pretrained(config.encoder.model_name)
    return DINOv3Encoder(backbone, patch_size=config.mask.patch_size).to(device)


def build_models(config: Config) -> tuple[DINOv3Encoder, JEPAPredictor]:
    """Load one frozen backbone and infer the predictor's output width."""
    encoder = build_encoder(config)
    predictor = JEPAPredictor(encoder.output_dim, config.grid_size, **config.predictor.model_dump())
    return encoder, predictor.to(next(encoder.parameters()).device)


def _precision(config: Config) -> torch.dtype:
    """Prefer native BF16, then CUDA FP16 with scaling, otherwise FP32."""
    if config.training.mixed_precision == "fp32" or not torch.cuda.is_available():
        return torch.float32
    if torch.cuda.is_bf16_supported(including_emulation=False):
        return torch.bfloat16
    return torch.float16 if torch.cuda.get_device_capability() >= (5, 3) else torch.float32


def forward_batch(
    encoder: DINOv3Encoder, predictor: JEPAPredictor, batch: Batch, dtype: torch.dtype
) -> tuple[Tensor, Tensor, Tensor]:
    """Return context, predictions and aligned targets for one batch."""
    device = next(predictor.parameters()).device
    images, enc, pred = batch
    images = images.to(device, non_blocking=True)
    enc = [mask.to(device, non_blocking=True) for mask in enc]
    pred = [mask.to(device, non_blocking=True) for mask in pred]
    with torch.autocast(device.type, dtype=dtype, enabled=dtype != torch.float32):
        # [B, K, D] for one visible mask. The frozen encoder uses no_grad.
        context = torch.cat([encoder(images, mask) for mask in enc])
        full = encoder(images)
        predictions = predictor(context, enc, pred)
        # [P * C * B, M, D] ordered by target, context, then image.
        targets = apply_masks(full, [mask for mask in pred for _ in enc])
    if predictions.shape != targets.shape:
        raise ValueError("Prediction and target shapes must match exactly")
    return context, predictions, targets


def _loss(predictions: Tensor, targets: Tensor) -> Tensor:
    """Compute Smooth L1 in FP32 before any optimizer update."""
    loss = F.smooth_l1_loss(predictions.float(), targets.float())
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite Smooth L1 loss")
    return loss


def train_one_epoch(
    encoder: DINOv3Encoder, predictor: JEPAPredictor, loader: DataLoader,
    optimizer: AdamW, scaler: torch.amp.GradScaler, config: Config, global_step: int,
) -> float:
    """Update only the predictor and return the image-weighted mean loss."""
    encoder.eval()
    predictor.train()
    dtype = _precision(config)
    total = 0.0
    for step, batch in enumerate(tqdm(loader, desc="Train", leave=False), global_step + 1):
        update_schedules(optimizer, config.training, step, len(loader))
        optimizer.zero_grad(set_to_none=True)
        _, predictions, targets = forward_batch(encoder, predictor, batch, dtype)
        loss = _loss(predictions, targets)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total += loss.item() * len(batch[0])
    return total / len(loader.dataset)


@torch.no_grad()
def validate(
    encoder: DINOv3Encoder, predictor: JEPAPredictor, loader: DataLoader, dtype: torch.dtype
) -> float:
    """Evaluate the same slices and masks each epoch without gradients."""
    encoder.eval()
    predictor.eval()
    total = 0.0
    for batch in tqdm(loader, desc="Validation", leave=False):
        _, predictions, targets = forward_batch(encoder, predictor, batch, dtype)
        total += _loss(predictions, targets).item() * len(batch[0])
    return total / len(loader.dataset)


def _peak_memory() -> float | None:
    """Report peak tensor memory in MiB on CUDA devices."""
    return torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else None


def benchmark(config: Config, data_dir: str | Path, batches: int = 3) -> dict[str, Any]:
    """Time training forwards and backwards without changing any weights."""
    if batches < 1:
        raise ValueError("At least one batch is required")
    loader, _ = build_dataloaders(config, data_dir)
    encoder, predictor = build_models(config)
    dtype = _precision(config)
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    count = 0
    for batch in islice(loader, batches):
        predictor.zero_grad(set_to_none=True)
        context, predictions, targets = forward_batch(encoder, predictor, batch, dtype)
        scaler.scale(_loss(predictions, targets)).backward()
        count += len(batch[0])
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    seconds = perf_counter() - start
    return {
        "context": tuple(context.shape), "predictions": tuple(predictions.shape),
        "targets": tuple(targets.shape), "precision": str(dtype),
        "seconds": seconds, "images_per_second": count / seconds,
        "peak_gpu_mib": _peak_memory(),
    }


def _split_digest(train_loader: DataLoader, val_loader: DataLoader) -> str:
    """Detect changes to subset membership or ordering without storing filenames."""
    digest = hashlib.sha256()
    for loader in (train_loader, val_loader):
        digest.update(b"\0")
        for path in loader.dataset.paths:
            digest.update(path.name.encode() + b"\n")
    return digest.hexdigest()


def save_checkpoint(path: Path, state: dict[str, Any]) -> None:
    """Replace the previous file only after the new checkpoint is complete."""
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def load_checkpoint(
    path: str | Path, config: Config, predictor: JEPAPredictor, optimizer: AdamW,
    scaler: torch.amp.GradScaler, loader: DataLoader, split_digest: str,
) -> dict[str, Any]:
    """Restore a completed epoch and the next training batch's random streams."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    # Evaluation settings do not affect training or older checkpoints.
    saved = Config.model_validate(state["config"])
    if saved.model_dump(exclude=NOT_PHASE1) != config.model_dump(exclude=NOT_PHASE1):
        raise ValueError("Resume requires the original experiment configuration")
    if state["split_digest"] != split_digest or state["steps_per_epoch"] != len(loader):
        raise ValueError("The training or validation split has changed")
    if state["global_step"] != state["epoch"] * len(loader):
        raise ValueError("Invalid scheduler step for a completed epoch")
    predictor.load_state_dict(state["predictor"])
    optimizer.load_state_dict(state["optimizer"])
    if scaler.is_enabled() and state["scaler"]:
        scaler.load_state_dict(state["scaler"])

    rng = state["rng"]
    random.setstate(rng["python"])
    torch.set_rng_state(rng["torch"])
    if torch.cuda.is_available() and rng["cuda"] is not None:
        torch.cuda.set_rng_state(rng["cuda"])
    loader.generator.set_state(rng["loader"])
    loader.collate_fn.rng.setstate(rng["masks"])
    return state


def _write_metrics(folder: Path, history: list[Metrics], ylabel: str = "Smooth L1 loss") -> None:
    """Rebuild the CSV and plot from completed epochs, including after resume."""
    with (folder / "metrics.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    figure = Figure(figsize=(7, 4), layout="constrained")
    axes = figure.subplots()
    for key, label in (("train_loss", "Train"), ("validation_loss", "Validation")):
        axes.plot([row["epoch"] for row in history], [row[key] for row in history], label=label)
    axes.set(xlabel="Epoch", ylabel=ylabel)
    axes.legend()
    figure.savefig(folder / "loss_curve.png")


def train(
    config: Config, data_dir: str | Path, output_dir: str | Path,
    resume_from: str | Path | None = None,
) -> list[Metrics]:
    """Train or resume at an epoch boundary and return the full metric history."""
    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)
    last = folder / "last_checkpoint.pt"
    best = folder / "best_checkpoint.pt"
    if resume_from is None and (last.exists() or best.exists()):
        raise FileExistsError("Choose a new experiment directory or resume the last checkpoint")
    if resume_from is not None and Path(resume_from).resolve() != last.resolve():
        raise ValueError("Resume from last_checkpoint.pt in the same experiment directory")

    cfg = config.training
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    training, validation = build_dataloaders(config, data_dir)
    digest = _split_digest(training, validation)
    encoder, predictor = build_models(config)
    optimizer = build_optimizer(predictor, cfg)
    dtype = _precision(config)
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    history: list[Metrics] = []
    step = stale = 0
    best_loss = float("inf")
    if resume_from is not None:
        state = load_checkpoint(last, config, predictor, optimizer, scaler, training, digest)
        history = state["history"]
        step = state["global_step"]
        stale = state["epochs_without_improvement"]
        best_loss = state["best_validation_loss"]
        if stale == 0:
            save_checkpoint(best, state)
        _write_metrics(folder, history)
        del state

    (folder / "config.yaml").write_text(
        yaml.safe_dump(config.model_dump(), sort_keys=False), encoding="utf-8"
    )
    for epoch in range(len(history) + 1, cfg.num_epochs + 1):
        if stale >= cfg.patience:
            break
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        train_loss = train_one_epoch(encoder, predictor, training, optimizer, scaler, config, step)
        train_seconds = perf_counter() - start
        step += len(training)
        val_loss = validate(encoder, predictor, validation, dtype)
        if val_loss < best_loss:
            best_loss, stale = val_loss, 0
        else:
            stale += 1
        history.append({
            "epoch": epoch, "train_loss": train_loss, "validation_loss": val_loss,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "weight_decay": optimizer.param_groups[0]["weight_decay"],
            "seconds": perf_counter() - start,
            "images_per_second": len(training.dataset) / train_seconds,
            "peak_gpu_mib": _peak_memory(),
        })
        # Both schedules are pure functions of global_step, epoch length and config.
        state = {
            "epoch": epoch, "global_step": step, "steps_per_epoch": len(training),
            "best_validation_loss": best_loss, "epochs_without_improvement": stale,
            "config": config.model_dump(), "backbone": config.encoder.model_name,
            "predictor": predictor.state_dict(), "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(), "history": history, "split_digest": digest,
            "rng": {
                "python": random.getstate(), "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
                "loader": training.generator.get_state(),
                "masks": training.collate_fn.rng.getstate(),
            },
        }
        save_checkpoint(last, state)
        if stale == 0:
            save_checkpoint(best, state)
        _write_metrics(folder, history)
        print(f"Epoch {epoch}/{cfg.num_epochs} | train {train_loss:.6f} | validation {val_loss:.6f}")
    return history
