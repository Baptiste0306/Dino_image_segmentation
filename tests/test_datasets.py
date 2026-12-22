from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from PIL import Image
from pydantic import ValidationError
from transformers import DINOv3ViTConfig, DINOv3ViTModel

from src.config import Config, load_config
from src.data.dataset import build_dataloaders, patient_id
from src.data.transforms import crop_box, make_transforms
from src.evaluation.data import test_dataset as read_test, training_paths
from src.evaluation.evaluate import evaluate_intensity_heads, evaluate_jepa
from src.inference.anomaly_maps import foreground
from src.models.dinov3_encoder import DINOv3Encoder
from src.models.predictor import JEPAPredictor
from src.training.train import _split_digest, build_encoder, build_models


@pytest.fixture
def bmad(tmp_path: Path) -> Path:
    """Two slices per patient, with one patient shared by valid and test."""
    root = tmp_path / "BraTS2021_slice"
    for folder, patient, start in [
        ("train/good", "00001", 10),
        ("valid/good", "00002", 60),
        ("valid/Ungood", "00003", 40),
        ("test/good", "00004", 20),
        ("test/Ungood", "00002", 70),
    ]:
        base = root / folder
        images = base if folder.startswith("train") else base / "img"
        images.mkdir(parents=True)
        for i in (start, start + 1):
            name = f"{patient}_{i}.png"
            Image.new("L", (24, 30), i).save(images / name)
            if images != base:
                (base / "label").mkdir(exist_ok=True)
                mask = Image.new("L", (24, 30))
                if "Ungood" in folder:
                    mask.putpixel((i % 24, 5), 255)
                mask.save(base / "label" / name)
    return root


def test_shared_heads(bmad: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Five different predictors must cost one encoder pass per full or masked batch."""
    cfg = load_config()
    cfg.data.dataset = "bmad"
    cfg.data.crop_size = 64
    cfg.mask.patch_size = 8
    cfg.predictor.embed_dim = 32
    cfg.predictor.num_heads = 4
    cfg.evaluation.batch_size = 3  # Exercise a shorter last batch.
    cfg.evaluation.jepa.num_masks = 6
    model = DINOv3ViTModel(DINOv3ViTConfig(
        image_size=64, patch_size=8, hidden_size=24, intermediate_size=48,
        num_register_tokens=4, num_hidden_layers=1, num_attention_heads=3,
    ))
    monkeypatch.setattr("src.training.train.AutoModel.from_pretrained", lambda name: model)
    digest = _split_digest(*build_dataloaders(cfg, bmad))
    paths = {}
    for name in ("baseline", "EXP-01", "EXP-02", "EXP-03", "EXP-04"):
        cfg.training.intensity.experiment = name
        _, head = build_models(cfg)
        paths[name] = tmp_path / f"{name}.pt"
        snapshot = cfg.model_dump()
        if name == "baseline":
            # Older checkpoints predate the change to training mask placement.
            del snapshot["mask"]["include_last_position"]
        torch.save({"config": snapshot, "backbone": cfg.encoder.model_name,
                    "split_digest": digest, "predictor": head.state_dict()}, paths[name])

    calls = []
    forward = DINOv3Encoder.forward

    def count(self, images, indices=None):
        calls.append((len(images), indices is None))
        return forward(self, images, indices)

    monkeypatch.setattr(DINOv3Encoder, "forward", count)
    with pytest.warns(UserWarning, match="overlap"):
        expected = {name: evaluate_jepa(path, bmad, cfg.evaluation) for name, path in paths.items()}
        separate = calls.copy()
        calls.clear()
        loads = []
        load = JEPAPredictor.load_state_dict

        def count_load(self, weights):
            loads.append(id(self))
            return load(self, weights)

        monkeypatch.setattr(JEPAPredictor, "load_state_dict", count_load)
        with patch("src.evaluation.evaluate.build_encoder", wraps=build_encoder) as build:
            actual = evaluate_intensity_heads(paths, bmad, cfg.evaluation)
            build.assert_called_once()
    assert len(loads) == len(paths) and len(set(loads)) == 1
    assert calls and calls * 5 == separate
    for name in paths:
        assert actual[name] == pytest.approx(expected[name])
    with patch("src.evaluation.evaluate.disk_usage") as usage:
        usage.return_value.free = 0
        with pytest.warns(UserWarning, match="overlap"), pytest.raises(OSError, match="disk space"):
            evaluate_intensity_heads(paths, bmad, cfg.evaluation)
    with pytest.raises(ValueError, match="training.intensity.experiment='EXP-02', expected 'EXP-01'"):
        evaluate_intensity_heads({**paths, "EXP-01": paths["EXP-02"]}, bmad, cfg.evaluation)
    state = torch.load(paths["EXP-01"], map_location="cpu", weights_only=True)
    state["config"]["mask"]["pred_mask_scale"] = (0.1, 0.2)
    state["split_digest"] = "different"
    torch.save(state, paths["EXP-01"])
    with pytest.raises(ValueError, match="split_digest") as error:
        evaluate_intensity_heads(paths, bmad, cfg.evaluation)
    assert "mask.pred_mask_scale" in str(error.value)


def test_dataset_config() -> None:
    """A missing dataset field means MedIAnomaly in saved configurations."""
    snapshot = load_config().model_dump()
    del snapshot["data"]["dataset"]
    assert Config.model_validate(snapshot).data.dataset == "medianomaly"
    snapshot["data"]["dataset"] = "other"
    with pytest.raises(ValidationError):
        Config.model_validate(snapshot)


def test_bmad_splits(bmad: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The validation ratio must never repartition official BMAD files."""
    config = load_config()
    config.data.dataset = "bmad"
    config.training.num_workers = 0
    config.training.validation_ratio = 0.9
    train, val = build_dataloaders(config, bmad)
    assert patient_id(Path("00002_60.png"), "bmad") == "00002"
    assert [p.name for p in train.dataset.paths] == ["00001_10.png", "00001_11.png"]
    assert [p.name for p in val.dataset.paths] == ["00002_60.png", "00002_61.png"]
    assert training_paths(config, bmad, _split_digest(train, val)) == (
        train.dataset.paths, val.dataset.paths,
    )
    assert torch.equal(next(iter(val))[0], next(iter(val))[0])
    with pytest.warns(UserWarning, match="validation/test patient overlap: 1"):
        test = read_test(config, bmad, train.dataset.paths + val.dataset.paths)
    assert [sample.label for sample in test] == [0, 0, 1, 1]
    assert not test[0].mask.any()
    assert test[2].mask[5, 70 % 24] and test[3].mask[5, 71 % 24]
    assert test[2].image.shape == val.dataset[0].shape
    assert all(p.name == mask.name for p, mask in test.annotations.items())
    output = capsys.readouterr().out
    for group in ("train/good", "valid/good", "valid/Ungood", "test/good", "test/Ungood"):
        assert group in output
    assert "slices=2 | patients=1" in output


def test_bmad_missing_label(bmad: Path) -> None:
    """Reject missing pairs even if the number of files is unchanged."""
    cfg = load_config()
    cfg.data.dataset = "bmad"
    path = bmad / "test/good/label/00004_20.png"
    path.rename(path.with_name("unrelated.png"))
    with pytest.warns(UserWarning, match="validation/test"), pytest.raises(FileNotFoundError):
        read_test(cfg, bmad)


def test_bmad_case(bmad: Path) -> None:
    """Require the official capital U even on case-insensitive filesystems."""
    cfg = load_config()
    cfg.data.dataset = "bmad"
    folder = bmad / "valid/Ungood"
    folder.rename(folder.with_name("wrong")).rename(folder.with_name("ungood"))
    with pytest.raises(FileNotFoundError, match="Ungood"):
        build_dataloaders(cfg, bmad)


def test_bmad_rgba(bmad: Path) -> None:
    """Opaque black must stay background and transparent RGB data must survive."""
    config = load_config()
    config.data.dataset = "bmad"
    image = Image.new("RGBA", (24, 30), (0, 0, 0, 255))
    image.paste((50, 80, 120, 0), (5, 6, 15, 20))
    rgb = image.convert("RGB")
    assert crop_box(image) == crop_box(rgb) == (3, 4, 17, 22)
    train = make_transforms(train=True, **config.data.transform_kwargs())
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        actual = train(image)
        torch.manual_seed(42)
        assert torch.equal(actual, train(rgb))

    name = "00002_70.png"
    folder = bmad / "test/Ungood"
    image.save(folder / "img" / name)
    mask = Image.new("RGBA", image.size, (0, 0, 0, 255))
    mask.putpixel((8, 9), (255, 0, 0, 0))
    mask.save(folder / "label" / name)
    with pytest.warns(UserWarning, match="validation/test"):
        dataset = read_test(config, bmad)
    sample = dataset[2]
    assert sample.original.shape == (30, 24, 3)
    assert sample.box == crop_box(rgb)
    assert torch.equal(sample.image, dataset.transform(rgb))
    assert foreground(sample.original, True).sum() == 140
    assert sample.mask.sum() == 1 and sample.mask[9, 8]
