import json
import re
import warnings
from collections import defaultdict
from collections.abc import Callable, Iterator
from pathlib import Path
from random import Random

import torch
from PIL import Image
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from src.config import Config
from src.data.multiblock import MaskCollator
from src.data.transforms import make_transforms

Batch = tuple[Tensor, list[Tensor], list[Tensor]]
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


class BraTSDataset(Dataset):
    """Keep only slice paths in memory and decode one image at a time."""

    def __init__(self, paths: list[Path], transform: Callable[[Image.Image], Tensor]) -> None:
        self.paths = paths
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> Tensor:
        """Close the file immediately after transforming the slice."""
        with Image.open(self.paths[index]) as image:
            return self.transform(image)


# MedIAnomaly datasets shipped as images/ plus data.json, with image-level labels only.
JSON_DATASETS = ("lag", "vincxr")

def patient_id(path: Path, dataset: str) -> str | None:
    """Keep BMAD patient prefixes intact and preserve MedIAnomaly grouping."""
    if dataset == "bmad":
        match = re.fullmatch(r"(\d+)_\d+", path.stem)
        return match[1] if match else None
    if dataset in JSON_DATASETS:
        # LAG and VinCXR file names carry no patient identifier.
        return None
    match = re.search(
        r"(?:^|[_-])(?:brats2021[_-]|brats(?!2021)[_-]?|patient[_-]?|case[_-]?)(\d+)(?:[_-]|$)",
        path.stem, re.IGNORECASE,
    )
    return str(int(match[1])) if match else None


def image_paths(folder: Path) -> list[Path]:
    """List slices in a stable order without decoding any images."""
    paths = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    if not paths:
        raise ValueError(f"No images in {folder}")
    return paths


def describe(paths: list[Path], dataset: str, group: str) -> set[str]:
    """Print slice and distinct patient counts without exposing patient names."""
    ids = [patient_id(path, dataset) for path in paths]
    patients = {value for value in ids if value is not None}
    print(f"{dataset} {group} | slices={len(paths)} | patients={len(patients)} | unknown_ids={ids.count(None)}")
    if dataset == "bmad" and None in ids:
        warnings.warn(f"Unknown patient IDs in {group}. Overlap checks are incomplete.", stacklevel=2)
    return patients


def bmad_groups(root: Path, split: str) -> tuple[list[Path], list[Path]]:
    """Respect the case-sensitive class names in both official evaluation splits."""
    folder = root / split
    names = {p.name for p in folder.iterdir() if p.is_dir()}
    for name in ("good", "Ungood"):
        if name not in names:
            raise FileNotFoundError(folder / name)
    return image_paths(folder / "good" / "img"), image_paths(folder / "Ungood" / "img")


def json_groups(root: Path, split: str) -> dict[str, list[Path]]:
    """Read a MedIAnomaly data.json (LAG, VinCXR): "0" lists normal and "1" abnormal images."""
    with (root / "data.json").open(encoding="utf-8") as file:
        groups = json.load(file)[split]
    if set(groups) != ({"0"} if split == "train" else {"0", "1"}):
        raise ValueError(f"Unexpected classes in {split}: {sorted(groups)}")
    result = {label: [root / "images" / name for name in names] for label, names in groups.items()}
    for paths in result.values():
        missing = [path for path in paths if not path.is_file()]
        if missing:
            raise FileNotFoundError(missing[0])
    return result


def _split(
    source: Path | list[Path], ratio: float, seed: int, dataset: str = "medianomaly"
) -> tuple[list[Path], list[Path]]:
    """Shuffle patient groups, falling back to slices for unknown IDs."""
    paths = image_paths(source) if isinstance(source, Path) else sorted(source)
    groups = defaultdict(list)
    unknown = 0
    for path in paths:
        patient = patient_id(path, dataset)
        if patient is None:
            unknown += 1
        groups[patient if patient is not None else path].append(path)
    if unknown:
        warnings.warn(
            f"No patient ID for {unknown}/{len(paths)} slices. Splitting these by slice; "
            "patient separation cannot be guaranteed.", stacklevel=2,
        )
    if len(groups) < 2:
        raise ValueError(f"Need at least two independent groups of images in {source}")

    keys = list(groups)
    Random(seed).shuffle(keys)
    count = max(1, min(len(keys) - 1, round(len(keys) * ratio)))
    validation = [p for key in keys[:count] for p in groups[key]]
    training = [p for key in keys[count:] for p in groups[key]]
    return training, validation


class _ValidationLoader(DataLoader):
    """Replay the same masks even when collation runs in the main process."""

    def __iter__(self) -> Iterator[Batch]:
        self.collate_fn.rng.seed(self.collate_fn.seed)
        return super().__iter__()


def build_dataloaders(config: Config, data_dir: str | Path) -> tuple[DataLoader, DataLoader]:
    """Use only normal slices for training and checkpoint selection."""
    cfg = config.training
    root = Path(data_dir)
    dataset = config.data.dataset
    if dataset == "bmad":
        train = image_paths(root / "train" / "good")
        val, abnormal = bmad_groups(root, "valid")
        describe(train, dataset, "train/good")
        describe(val, dataset, "valid/good")
        describe(abnormal, dataset, "valid/Ungood (excluded)")
    elif dataset in JSON_DATASETS:
        # No official validation split: hold out normal training images only.
        train, val = _split(json_groups(root, "train")["0"], cfg.validation_ratio, cfg.seed, dataset)
        describe(train, dataset, "train/0")
        describe(val, dataset, "valid/0 (held out from train)")
    else:
        train, val = _split(root / "train", cfg.validation_ratio, cfg.seed)
        describe(train, dataset, "train/normal")
        describe(val, dataset, "valid/normal")
    data = config.data.transform_kwargs()
    mask = config.mask.model_dump()
    options = dict(
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory and torch.cuda.is_available(),
    )
    # With workers, the loader generator supplies fresh training seeds each epoch.
    collator = MaskCollator(config.data.crop_size, **mask, seed=None if cfg.num_workers else cfg.seed)
    training = DataLoader(
        BraTSDataset(train, make_transforms(train=True, **data)),
        shuffle=True, generator=torch.Generator().manual_seed(cfg.seed),
        collate_fn=collator, **options,
    )
    validation = _ValidationLoader(
        BraTSDataset(val, make_transforms(train=False, **data)),
        generator=torch.Generator().manual_seed(cfg.seed),
        collate_fn=MaskCollator(config.data.crop_size, **mask, seed=cfg.seed),
        **options,
    )
    return training, validation
