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


def _patient_id(path: Path) -> str | None:
    """Recognize BraTS2021_01234_flair_80 and explicit patient/case IDs."""
    match = re.search(
        r"(?:^|[_-])(?:brats2021[_-]|brats(?!2021)[_-]?|patient[_-]?|case[_-]?)(\d+)(?:[_-]|$)",
        path.stem, re.IGNORECASE,
    )
    return str(int(match[1])) if match else None


def _split(folder: Path, ratio: float, seed: int) -> tuple[list[Path], list[Path]]:
    """Shuffle patient groups, falling back to slices only for unknown IDs."""
    paths = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    groups = defaultdict(list)
    unknown = 0
    for path in paths:
        patient = _patient_id(path)
        if patient is None:
            unknown += 1
        groups[patient if patient is not None else path].append(path)
    if unknown:
        warnings.warn(
            f"No patient ID for {unknown}/{len(paths)} slices. Splitting these by slice; "
            "patient separation cannot be guaranteed.", stacklevel=2,
        )
    if len(groups) < 2:
        raise ValueError(f"Need at least two independent groups of images in {folder}")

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
    """Use only the normal training directory for both subsets."""
    cfg = config.training
    train, val = _split(Path(data_dir) / "train", cfg.validation_ratio, cfg.seed)
    data = config.data.model_dump()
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
