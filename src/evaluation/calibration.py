"""Healthy raw scores only. Temporary indexes live on local disk, never on Drive."""

from pathlib import Path
from tempfile import TemporaryFile

import numpy as np

from src.config import CalibrationSource
from src.evaluation.scores import METHODS

SPLITS = ("train", "validation")


def missing_references(folder: str | Path) -> dict[str, tuple[str, ...]]:
    """Identify missing split/method pairs without loading a checkpoint."""
    missing = {}
    for split in SPLITS:
        names = tuple(name for name in METHODS if not (Path(folder) / f"{split}_{name}.npy").exists())
        if names:
            missing[split] = names
    return missing


def score_cutoffs(thresholds: np.ndarray, dtype: np.dtype) -> np.ndarray:
    """Round cutoffs down to the score dtype so searchsorted never upcasts a huge map."""
    cutoffs = thresholds.astype(dtype)
    rounded_up = cutoffs.astype(float) > thresholds
    cutoffs[rounded_up] = np.nextafter(cutoffs[rounded_up], -np.inf)
    return cutoffs


def local_array(size: int, dtype: np.dtype) -> np.memmap:
    """Let the OS page large arrays out of RAM and release them with the mapping."""
    with TemporaryFile() as file:
        return np.memmap(file, mode="w+", dtype=dtype, shape=(size,))


def reference_scores(folder: Path, method: str, source: CalibrationSource) -> np.ndarray:
    """Pool pixels with their original multiplicity, without modifying saved arrays."""
    if source not in (*SPLITS, "train_validation"):
        raise ValueError(f"Unknown calibration source: {source}")
    splits = SPLITS if source == "train_validation" else (source,)
    arrays = []
    for split in splits:
        path = folder / f"{split}_{method}.npy"
        if not path.exists():
            raise FileNotFoundError(f"Missing {path.name}. Run complete_calibration first.")
        values = np.load(path, mmap_mode="r")
        if values.ndim != 1 or not values.size:
            raise ValueError(f"Invalid reference: {path}")
        arrays.append(values)
    pooled = local_array(sum(a.size for a in arrays), np.result_type(*arrays))
    np.concatenate(arrays, out=pooled)
    if not np.isfinite(pooled.min()) or not np.isfinite(pooled.max()):
        raise ValueError("Non-finite healthy scores")
    return pooled


class Reference:
    """Index the pooled distribution once for exact linear quantiles and split FPRs."""

    def __init__(self, folder: Path, method: str, source: CalibrationSource) -> None:
        self.values = reference_scores(folder, method, source)
        self.values.sort()
        # With both splits pooled, indexing just validation suffices to recover train counts.
        self.source = source
        self.other = None
        split = "train" if source == "validation" else "validation"
        if (folder / f"{split}_{method}.npy").exists():
            self.other = reference_scores(folder, method, split)
            self.other.sort()

    def thresholds(self, quantiles: np.ndarray) -> np.ndarray:
        """Interpolate neighboring order statistics as in np.quantile(method='linear')."""
        if not np.all((quantiles >= 0) & (quantiles <= 1)):
            raise ValueError("Expected quantiles in [0, 1]")
        position = quantiles * (len(self.values) - 1)
        low = position.astype(np.int64)
        high = np.ceil(position).astype(np.int64)
        left, right = self.values[low], self.values[high]
        weight = position - low
        delta = right - left
        return np.where(weight < 0.5, left + delta * weight, right - delta * (1 - weight))

    def above(self, thresholds: np.ndarray) -> dict[str, np.ndarray]:
        """Count healthy pixels strictly above each cutoff, separately by split."""
        def count(values: np.ndarray) -> np.ndarray:
            cutoffs = score_cutoffs(thresholds, values.dtype)
            return len(values) - values.searchsorted(cutoffs, side="right")

        total = count(self.values)
        if self.other is None:
            return {self.source: total}
        other = count(self.other)
        if self.source == "train_validation":
            return {"train": total - other, "validation": other}
        return {self.source: total, ("train" if self.source == "validation" else "validation"): other}
