import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset

from src.config import Config
from src.data.dataset import IMAGE_EXTENSIONS, _patient_id, build_dataloaders
from src.data.transforms import crop_box, make_transforms
from src.training.train import _split_digest


@dataclass
class Slice:
    """Keep the original pixel geometry alongside the model input."""

    image: Tensor
    original: np.ndarray
    mask: np.ndarray
    label: int
    name: str
    box: tuple[int, int, int, int]


def training_paths(
    config: Config, data_dir: str | Path, digest: str
) -> tuple[list[Path], list[Path]]:
    """Reconstruct and verify the split before fitting or calibration."""
    train, val = build_dataloaders(config, data_dir)
    if _split_digest(train, val) != digest:
        raise ValueError("Training/validation split differs from the checkpoint")
    return train.dataset.paths, val.dataset.paths


class EvaluationDataset(Dataset):
    """Read deterministic slices and optional original-resolution annotations."""

    def __init__(
        self, config: Config, paths: list[Path], annotations: dict[Path, Path] | None = None
    ) -> None:
        self.paths = paths
        self.annotations = annotations or {}
        self.transform = make_transforms(train=False, **config.data.model_dump())
        self.margin = config.data.count_border_pixels

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> Slice:
        path = self.paths[index]
        with Image.open(path) as image:
            box = crop_box(image, self.margin)
            tensor = self.transform(image)
            original = np.array(image)
        label = int(path in self.annotations)
        if label:
            with Image.open(self.annotations[path]) as annotation:
                mask = np.array(annotation) != 0
                if mask.ndim == 3:
                    mask = mask[:, :, :3].any(axis=2)
            if mask.shape != original.shape[:2]:
                raise ValueError(f"Annotation size mismatch for {path.name}")
        else:
            mask = np.zeros(original.shape[:2], dtype=bool)
        return Slice(tensor, original, mask, label, path.name, box)


def test_dataset(
    config: Config, data_dir: str | Path, normal_pool: list[Path] | None = None
) -> EvaluationDataset:
    """Pair tumor slices using MedIAnomaly's flair-to-seg filename convention."""
    root = Path(data_dir) / "test"
    groups = []
    for folder in ("normal", "tumor"):
        paths = sorted(
            p for p in (root / folder).iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not paths:
            raise ValueError(f"No test images in {folder}")
        groups.append(paths)
    normal, tumor = groups
    paths = normal + tumor
    if len({p.name for p in paths}) != len(paths):
        raise ValueError("Duplicate slice names across test classes")
    seen = {p.name for p in normal_pool or []}
    patients = {_patient_id(p) for p in normal_pool or []} - {None}
    if any(p.name in seen or _patient_id(p) in patients for p in paths):
        raise ValueError("Test slice or patient overlaps the training/validation pool")
    if any(_patient_id(p) is None for p in paths):
        warnings.warn("Unknown test patient IDs. Patient separation cannot be guaranteed.", stacklevel=2)

    annotations = {}
    for path in tumor:
        annotation = root / "annotation" / path.name.replace("flair", "seg")
        if not annotation.is_file():
            raise FileNotFoundError(annotation)
        annotations[path] = annotation
    if len(set(annotations.values())) != len(tumor):
        raise ValueError("Multiple tumor slices point to the same annotation")
    return EvaluationDataset(config, paths, annotations)
