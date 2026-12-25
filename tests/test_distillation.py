import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from PIL import Image
from transformers import DINOv3ViTConfig, DINOv3ViTModel

from src.config import Config, load_config
from src.data.dataset import build_dataloaders
from src.evaluation.evaluate import evaluate, evaluate_saved
from src.evaluation.scores import SavedScores
from src.models.student import Student, distillation_score
from src.training.distill import distill
from src.training.train import _split_digest, build_models

PHASE2 = {"K-Means", "JEPA", "Distillation", "JEPA + Distillation"}


def _tiny_config() -> tuple[dict, Config]:
    data = load_config().model_dump()
    data["data"].update(dataset="medianomaly", crop_size=64)
    data["mask"].update(patch_size=8, num_pred_masks=2)
    data["predictor"].update(embed_dim=32, num_heads=4)
    data["training"].update(num_workers=0, validation_ratio=0.25)
    data["evaluation"].update(batch_size=2, num_visualizations=2)
    data["evaluation"]["kmeans"].update(n_clusters=3, batch_size=64, max_iter=3)
    data["evaluation"]["jepa"].update(num_masks=6)
    data["distillation"].update(embed_dim=32, depth=2, num_heads=4, batch_size=2, num_epochs=3)
    data["distillation"]["learning_rate"].update(warmup_epochs=1)
    return data, Config.model_validate(data)


def _tiny_teacher() -> DINOv3ViTModel:
    return DINOv3ViTModel(DINOv3ViTConfig(
        image_size=64, patch_size=8, hidden_size=24, intermediate_size=48,
        num_register_tokens=4, num_hidden_layers=1, num_attention_heads=3,
    ))


def test_student_shapes() -> None:
    _, cfg = _tiny_config()
    student = Student(24, cfg.grid_size, 8, cfg.distillation)
    images = torch.randn(3, 3, 64, 64)
    assert student(images).shape == (3, 64, 24)
    assert distillation_score(student, images, torch.zeros(3, 64, 24), 8).shape == (3, 8, 8)
    with pytest.raises(ValueError, match="patch grid"):
        student(torch.randn(1, 3, 32, 32))
    # The default student is the paper's: 6 layers, 6 heads, dimension 384.
    default = Student(384, 14, 16, load_config().distillation)
    assert 10e6 < sum(p.numel() for p in default.parameters()) < 12e6


def test_student_learns() -> None:
    """The MSE decreases when copying a fixed random teacher on a few images."""
    _, cfg = _tiny_config()
    torch.manual_seed(0)
    student = Student(24, cfg.grid_size, 8, cfg.distillation)
    images, targets = torch.randn(4, 3, 64, 64), torch.randn(4, 64, 24)
    optimizer = torch.optim.AdamW(student.parameters(), lr=1e-3)
    losses = []
    for _ in range(30):
        loss = torch.nn.functional.mse_loss(student(images), targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < 0.8 * losses[0]


def test_distill_and_evaluate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Train a tiny student in an experiment, then evaluate the four methods and replay them."""
    data, cfg = _tiny_config()
    root = tmp_path / "data"
    for folder in ("train", "test/normal", "test/tumor", "test/annotation"):
        (root / folder).mkdir(parents=True)
    rng = np.random.default_rng(42)
    for i in range(8):
        group = "train" if i < 6 else ("test/normal" if i == 6 else "test/tumor")
        array = rng.integers(10, 200, (40 + i, 50), dtype=np.uint8)
        Image.fromarray(array).save(root / group / f"patient_{i}_flair.png")
    mask = np.zeros_like(array)
    mask[10:20, 15:25] = 255
    Image.fromarray(mask).save(root / "test/annotation/patient_7_seg.png")

    model = _tiny_teacher()
    monkeypatch.setattr("src.training.train.AutoModel.from_pretrained", lambda name: model)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    _, predictor = build_models(cfg)
    experiment = tmp_path / "experiment"
    experiment.mkdir()
    # A phase 1 experiment written before phase 2 has no distillation section.
    old = {key: value for key, value in data.items() if key != "distillation"}
    (experiment / "config.yaml").write_text(yaml.safe_dump(old), encoding="utf-8")
    torch.save({"config": old, "backbone": cfg.encoder.model_name,
                "split_digest": _split_digest(*build_dataloaders(cfg, root)),
                "predictor": predictor.state_dict()}, experiment / "best_checkpoint.pt")

    # Without a student, the evaluation is unchanged.
    assert set(evaluate(experiment, root, output_dir=experiment / "phase1")) == {"K-Means", "JEPA"}

    history = distill(experiment, root, settings=cfg.distillation)
    assert len(history) == 3 and all(np.isfinite(row["train_loss"]) for row in history)
    folder = experiment / "student"
    assert {p.name for p in folder.iterdir()} >= {
        "best_student.pt", "last_student.pt", "metrics.csv", "loss_curve.png", "distillation.yaml",
    }
    with pytest.raises(FileExistsError):
        distill(experiment, root, settings=cfg.distillation)
    # Resuming a finished run trains no further epoch.
    assert distill(experiment, root, settings=cfg.distillation, resume=True) == history

    output = experiment / "phase2"
    results = evaluate(experiment, root, output_dir=output)
    assert set(results) == PHASE2
    for metrics in results.values():
        assert 0 <= metrics["image_auroc"] <= 1 and 0 <= metrics["pixel_auroc"] <= 1
    calibration = json.loads((output / "calibration.json").read_text())
    assert calibration["weight"] == 0.5
    assert calibration["JEPA"]["p99"] >= calibration["JEPA"]["median"]

    saved = SavedScores(output)
    assert list(saved.limits) == ["K-Means", "JEPA", "Distillation", "JEPA + Distillation"]
    item = saved[1]
    assert set(item.grids) == {"K-Means", "JEPA", "Distillation"}
    # The combined map is the weighted sum of the two calibrated maps.
    expected = sum(
        0.5 * (item.maps[name] - c["median"]) / (c["p99"] - c["median"])
        for name, c in ((n, calibration[n]) for n in ("JEPA", "Distillation"))
    )
    np.testing.assert_allclose(item.maps["JEPA + Distillation"], expected, rtol=1e-4, atol=1e-5)
    with np.load(output / "patch_statistics.npz") as stats:
        assert len(stats.files) == 9
    assert evaluate_saved(output, tmp_path / "replay") == results
    assert set(evaluate_saved(output, tmp_path / "mean", image_score="mean")) == PHASE2


def test_interrupted_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """If the session dies after inference, evaluate() only rebuilds the report."""
    test_distill_and_evaluate(tmp_path, monkeypatch)
    output = tmp_path / "experiment" / "phase2"
    expected = json.loads((output / "metrics.json").read_text())
    (output / "metrics.json").unlink()
    monkeypatch.setattr("src.evaluation.evaluate.Comparison", None)  # no model may be loaded
    results = evaluate(tmp_path / "experiment", tmp_path / "data", output_dir=output)
    assert results == expected
