import json
from pathlib import Path

import pytest
import torch
from PIL import Image
from pydantic import ValidationError

from src.config import Config, load_config
from src.data.dataset import build_dataloaders, patient_id
from src.data.transforms import crop_box, make_transforms
from src.evaluation.data import test_dataset as read_test, training_paths
from src.inference.anomaly_maps import foreground
from src.training.train import _split_digest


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


@pytest.fixture(params=["lag", "vincxr"])
def lag(request: pytest.FixtureRequest, tmp_path: Path) -> Path:
    """MedIAnomaly JSON layout: images/ plus data.json with image-level labels.

    LAG ships RGB JPEG fundus photos, VinCXR grayscale PNG chest X-rays.
    """
    root = tmp_path / request.param
    (root / "images").mkdir(parents=True)
    suffix, mode, color = (".jpg", "RGB", (180, 90, 50)) if request.param == "lag" else (".png", "L", 120)
    lists = {"train": [f"{i:04d}{suffix}" for i in range(10)], "0": [f"0100{suffix}", f"0101{suffix}"],
             "1": [f"0105{suffix}", f"0111{suffix}"]}
    for name in sum(lists.values(), []):
        Image.new(mode, (40, 40), color).save(root / "images" / name)
    data = {"train": {"0": lists["train"]}, "test": {"0": lists["0"], "1": lists["1"]}}
    (root / "data.json").write_text(json.dumps(data), encoding="utf-8")
    return root


def test_lag_splits(lag: Path) -> None:
    """Validation is held out from train["0"], reproducibly; test has empty masks."""
    config = load_config()
    config.data.dataset = lag.name
    config.training.num_workers = 0
    suffix = ".jpg" if lag.name == "lag" else ".png"
    with pytest.warns(UserWarning, match="patient separation"):
        train, val = build_dataloaders(config, lag)
    assert len(train.dataset) == 9 and len(val.dataset) == 1
    assert {p.name for p in train.dataset.paths + val.dataset.paths} == {f"{i:04d}{suffix}" for i in range(10)}
    with pytest.warns(UserWarning, match="patient separation"):
        assert build_dataloaders(config, lag)[0].dataset.paths == train.dataset.paths
    test = read_test(config, lag, train.dataset.paths + val.dataset.paths)
    assert [sample.label for sample in test] == [0, 0, 1, 1]
    assert not any(sample.mask.any() for sample in test)
    with pytest.raises(ValueError, match="overlaps"):
        read_test(config, lag, [lag / "images" / f"0105{suffix}"])
    data = json.loads((lag / "data.json").read_text())
    data["test"]["1"].append("missing.jpg")
    (lag / "data.json").write_text(json.dumps(data))
    with pytest.raises(FileNotFoundError, match="missing.jpg"):
        read_test(config, lag)
