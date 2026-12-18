import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

METHODS = ("K-Means", "JEPA")


@dataclass
class SavedSlice:
    """Original geometry and postprocessed scores before test-set normalization."""

    name: str
    label: int
    original: np.ndarray
    mask: np.ndarray
    roi: np.ndarray
    maps: dict[str, np.ndarray]


def normalize(scores: np.ndarray, limits: dict[str, float]) -> np.ndarray:
    """Use one pair of extrema per method, including for a constant map."""
    return (scores - limits["min"]) / (limits["max"] - limits["min"] + 1e-8)


class SavedScores:
    """Read one slice at a time without the model, weights or dataset."""

    def __init__(self, folder: str | Path) -> None:
        self.folder = Path(folder)
        self.records = json.loads((self.folder / "scores_manifest.json").read_text(encoding="utf-8"))
        self.limits = json.loads((self.folder / "normalization.json").read_text(encoding="utf-8"))

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> SavedSlice:
        record = self.records[index]
        with np.load(self.folder / "anomaly_maps" / record["file"], allow_pickle=False) as data:
            return SavedSlice(
                record["name"], record["label"], data["original"], data["mask"], data["roi"],
                {name: data[name] for name in self.limits},
            )
