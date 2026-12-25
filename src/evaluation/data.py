import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset

from src.config import Config
from src.data.dataset import (
    JSON_DATASETS, bmad_groups, build_dataloaders, describe, image_paths, json_groups, patient_id,
)
from src.data.transforms import crop_box, drop_alpha, make_transforms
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
    """Reconstruct and verify the split before fitting K-Means."""
    train, val = build_dataloaders(config, data_dir)
    if _split_digest(train, val) != digest:
        raise ValueError("Training/validation split differs from the checkpoint")
    return train.dataset.paths, val.dataset.paths


class EvaluationDataset(Dataset):
    """Read deterministic slices and optional original-resolution annotations."""

    def __init__(
        self, config: Config, paths: list[Path], annotations: dict[Path, Path] | None = None,
        *, tumor_paths: list[Path] | None = None,
    ) -> None:
        self.paths = paths
        self.annotations = annotations or {}
        self.tumors = set(self.annotations if tumor_paths is None else tumor_paths)
        self.transform = make_transforms(train=False, **config.data.transform_kwargs())
        self.margin = config.data.count_border_pixels

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> Slice:
        path = self.paths[index]
        with Image.open(path) as source:
            image = drop_alpha(source)
            box = crop_box(image, self.margin)
            tensor = self.transform(image)
            original = np.array(image)
        label = int(path in self.tumors)
        if path in self.annotations:
            with Image.open(self.annotations[path]) as annotation:
                # Only intensity channels can mark a lesion, never opacity.
                pixels = annotation.convert("L") if annotation.mode == "LA" else drop_alpha(annotation)
                mask = np.array(pixels) != 0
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
    """Keep official BMAD classes and the MedIAnomaly flair-to-seg convention."""
    dataset = config.data.dataset
    root = Path(data_dir) / "test"
    if dataset == "bmad":
        normal, tumor = bmad_groups(Path(data_dir), "test")
        patients = describe(normal, dataset, "test/good") | describe(tumor, dataset, "test/Ungood")
        valid = bmad_groups(Path(data_dir), "valid")
        valid_ids = {patient_id(p, dataset) for group in valid for p in group}
        overlap = patients & valid_ids
        if overlap:
            warnings.warn(
                f"BMAD validation/test patient overlap: {len(overlap)}. Official splits retained.",
                stacklevel=2,
            )
        annotations = {}
        for group in (normal, tumor):
            folder = group[0].parent.parent / "label"
            names = {p.name for p in folder.iterdir() if p.is_file()}
            for path in group:
                if path.name not in names:
                    raise FileNotFoundError(folder / path.name)
                annotations[path] = folder / path.name
    elif dataset in JSON_DATASETS:
        # Image-level labels only: every image gets an empty mask.
        groups = json_groups(Path(data_dir), "test")
        normal, tumor = groups["0"], groups["1"]
        describe(normal, dataset, "test/0")
        describe(tumor, dataset, "test/1")
        if {p.name for p in normal_pool or []} & {p.name for p in normal + tumor}:
            raise ValueError("Test image overlaps the training/validation pool")
        annotations = {}
    else:
        normal, tumor = image_paths(root / "normal"), image_paths(root / "tumor")
        patients = describe(normal, dataset, "test/normal") | describe(tumor, dataset, "test/tumor")
        test_names = {p.name for p in normal + tumor}
        if any(p.name in test_names or patient_id(p, dataset) in patients for p in normal_pool or []):
            raise ValueError("Test slice or patient overlaps the training/validation pool")
        if any(patient_id(p, dataset) is None for p in normal + tumor):
            warnings.warn("Unknown test patient IDs. Patient separation cannot be guaranteed.", stacklevel=2)
        annotations = {}
        for path in tumor:
            annotation = root / "annotation" / path.name.replace("flair", "seg")
            if not annotation.is_file():
                raise FileNotFoundError(annotation)
            annotations[path] = annotation

    paths = normal + tumor
    if len({p.name for p in paths}) != len(paths):
        raise ValueError("Duplicate slice names across test classes")
    if len(set(annotations.values())) != len(annotations):
        raise ValueError("Multiple slices point to the same annotation")
    return EvaluationDataset(config, paths, annotations, tumor_paths=tumor)
