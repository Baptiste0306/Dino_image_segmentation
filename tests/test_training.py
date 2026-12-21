import csv
from pathlib import Path

import pytest
import torch
from PIL import Image, ImageDraw
from transformers import DINOv3ViTConfig, DINOv3ViTModel

import src.training.train as training
from src.config import Config, load_config
from src.data.dataset import build_dataloaders
from src.training.optim import build_optimizer, update_schedules


@pytest.fixture
def config() -> Config:
    """Use a tiny grid and two epochs for offline CPU tests."""
    data = load_config().model_dump()
    data["data"]["dataset"] = "medianomaly"
    data["data"]["crop_size"] = 64
    data["mask"].update(patch_size=8, num_pred_masks=2)
    data["predictor"].update(embed_dim=32, num_heads=4, dropout=0.1)
    data["training"].update(batch_size=2, num_epochs=2, num_workers=0, validation_ratio=0.25)
    data["training"]["learning_rate"]["warmup_epochs"] = 1
    return Config.model_validate(data)


@pytest.fixture
def dataset(tmp_path: Path) -> Path:
    """Create four identifiable patients and an unreadable test image."""
    root = tmp_path / "BraTS2021"
    (root / "train").mkdir(parents=True)
    (root / "test").mkdir()
    (root / "test" / "forbidden.png").write_bytes(b"invalid")
    for patient in range(4):
        for index in range(2):
            image = Image.new("L", (80, 90), 10)
            ImageDraw.Draw(image).ellipse((10, 10, 70, 65), fill=50 + 40 * patient + index)
            image.save(root / "train" / f"BraTS2021_{patient:05}_flair_{index}.png")
    return root


@pytest.fixture
def backbone(monkeypatch: pytest.MonkeyPatch) -> DINOv3ViTModel:
    """Replace only the remote checkpoint lookup and force CPU execution."""
    model = DINOv3ViTModel(DINOv3ViTConfig(
        image_size=64, patch_size=8, num_register_tokens=4, hidden_size=24,
        intermediate_size=48, num_attention_heads=3, num_hidden_layers=1,
    ))
    monkeypatch.setattr(training.AutoModel, "from_pretrained", lambda name: model)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    return model


@pytest.mark.parametrize("workers", [0, 2])
def test_loaders(config: Config, dataset: Path, workers: int) -> None:
    """Check patient separation and repeated validation with and without workers."""
    config.training.num_workers = workers
    train, val = build_dataloaders(config, dataset)
    again, _ = build_dataloaders(config, dataset)
    assert train.dataset.paths == again.dataset.paths
    assert len(train.dataset) == 6 and len(val.dataset) == 2
    patients = {p.stem.split("_")[1] for p in train.dataset.paths}
    assert patients.isdisjoint(p.stem.split("_")[1] for p in val.dataset.paths)
    first, second = list(val)[0], list(val)[0]
    assert torch.equal(first[0], second[0])
    for a, b in zip(first[1] + first[2], second[1] + second[2]):
        assert torch.equal(a, b)


def test_intensity_preserves_split_masks_and_validation(config: Config, dataset: Path) -> None:
    def sample():
        torch.manual_seed(config.training.seed)
        training, validation = build_dataloaders(config, dataset)
        return training.dataset.paths, validation.dataset.paths, next(iter(training)), next(iter(validation))

    train_paths, val_paths, baseline, validation = sample()
    for preset in ("EXP-01", "EXP-02", "EXP-03", "EXP-04"):
        config.training.intensity.experiment = preset
        paths, held_out, batch, val = sample()
        assert paths == train_paths and held_out == val_paths
        assert not torch.equal(batch[0], baseline[0])
        assert torch.equal(val[0], validation[0])
        for actual, expected in ((batch, baseline), (val, validation)):
            for a, b in zip(actual[1] + actual[2], expected[1] + expected[2], strict=True):
                assert torch.equal(a, b)


def test_unknown_ids(config: Config, dataset: Path) -> None:
    """Warn when the split cannot guarantee patient separation."""
    Image.new("L", (32, 32)).save(dataset / "train" / "unknown.png")
    with pytest.warns(UserWarning, match="patient separation"):
        build_dataloaders(config, dataset)


def test_schedules(config: Config) -> None:
    """Check the MADJEPA first step, peak, cosine midpoint and endpoints."""
    model = torch.nn.Linear(8, 8)
    cfg = config.training
    opt = build_optimizer(model, cfg)
    points = []
    for step in range(1, 9):
        update_schedules(opt, cfg, step, 4)
        points.append((opt.param_groups[0]["lr"], opt.param_groups[0]["weight_decay"]))
        assert opt.param_groups[1]["weight_decay"] == 0
    rates, decay = zip(*points)
    assert rates[0] == pytest.approx(0.0004)
    assert rates[3] == pytest.approx(0.001)
    assert rates[5] == pytest.approx(0.0005005)
    assert rates[-1] == pytest.approx(1e-6)
    assert decay[3] == pytest.approx(0.22)
    assert sorted(decay) == list(decay)
    assert decay[-1] == pytest.approx(0.4)


def test_benchmark(config: Config, dataset: Path, backbone: DINOv3ViTModel) -> None:
    """Run the Colab preflight on two batches without storing any files."""
    report = training.benchmark(config, dataset, batches=2)
    assert report["predictions"] == report["targets"]
    assert report["context"][2] == backbone.config.hidden_size
    assert report["seconds"] > 0 and report["images_per_second"] > 0
    assert report["peak_gpu_mib"] is None


def test_resume(
    config: Config, dataset: Path, backbone: DINOv3ViTModel, tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Force a disconnect, then compare the resumed and uninterrupted runs."""
    original = {k: v.clone() for k, v in backbone.state_dict().items()}
    reference, folder = tmp_path / "reference", tmp_path / "experiment_01"
    training.train(config, dataset, reference)
    last = folder / "last_checkpoint.pt"
    run_epoch = training.train_one_epoch

    def interrupt(*args):
        if last.exists():
            raise ConnectionError("disconnected")
        return run_epoch(*args)

    monkeypatch.setattr(training, "train_one_epoch", interrupt)
    with pytest.raises(ConnectionError):
        training.train(config, dataset, folder)
    first = torch.load(last, weights_only=True)
    assert first["epoch"] == 1 and first["global_step"] == 3
    monkeypatch.setattr(training, "train_one_epoch", run_epoch)
    results = training.train(load_config(folder / "config.yaml"), dataset, folder, last)
    final = torch.load(last, weights_only=True)
    expected = torch.load(reference / last.name, weights_only=True)
    assert final["global_step"] == 6 and final["backbone"] == config.encoder.model_name
    assert len(results) == 2
    assert not torch.equal(first["predictor"]["mask_token"], final["predictor"]["mask_token"])
    for key in ("optimizer", "predictor", "best_validation_loss", "epochs_without_improvement"):
        torch.testing.assert_close(final[key], expected[key], rtol=0, atol=0)
    for row, other in zip(results, expected["history"]):
        for key in ("train_loss", "validation_loss", "learning_rate", "weight_decay"):
            assert row[key] == other[key]
    torch.testing.assert_close(original, backbone.state_dict(), rtol=0, atol=0)
    assert all(p.grad is None and not p.requires_grad for p in backbone.parameters())
    assert not backbone.training
    best = torch.load(folder / "best_checkpoint.pt", weights_only=True)
    assert best["best_validation_loss"] == min(row["validation_loss"] for row in results)
    with (folder / "metrics.csv").open() as file:
        assert len(list(csv.DictReader(file))) == 2
    with Image.open(folder / "loss_curve.png") as image:
        image.verify()
    with pytest.raises(FileExistsError):
        training.train(config, dataset, folder)


def test_early_stop_and_nonfinite(
    config: Config, dataset: Path, backbone: DINOv3ViTModel, tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stop after a plateau and refuse invalid training losses."""
    config.training.num_epochs = 4
    config.training.patience = 1
    monkeypatch.setattr(training, "validate", lambda *args: 1.0)
    assert len(training.train(config, dataset, tmp_path / "plateau")) == 2
    with torch.no_grad():
        next(backbone.parameters()).fill_(float("nan"))
    with pytest.raises(FloatingPointError):
        training.train(config, dataset, tmp_path / "invalid")
