import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

METHODS = ("K-Means", "JEPA")
# Added when a phase 2 student exists in the experiment.
COMBINED = "JEPA + Distillation"
PHASE2 = ("Distillation", COMBINED)


@dataclass
class SavedSlice:
    """Original geometry and postprocessed scores before test-set normalization."""

    name: str
    label: int
    original: np.ndarray
    mask: np.ndarray
    roi: np.ndarray
    maps: dict[str, np.ndarray]
    grids: dict[str, np.ndarray]


def normalize(scores: np.ndarray, limits: dict[str, float]) -> np.ndarray:
    """Scale with this method's global test extrema, leaving raw scores intact."""
    return (scores - limits["min"]) / (limits["max"] - limits["min"] + 1e-8)


class SavedScores:
    """Read one slice at a time without the model, weights or dataset."""

    def __init__(self, folder: str | Path) -> None:
        self.folder = Path(folder)
        self.records = json.loads((self.folder / "scores_manifest.json").read_text(encoding="utf-8"))
        self.limits = json.loads((self.folder / "normalization.json").read_text(encoding="utf-8"))

    def __len__(self) -> int:
        return len(self.records)

    def grids(self, index: int) -> dict[str, np.ndarray]:
        """Read only the small raw grids when no cached patch report is available."""
        path = self.folder / "anomaly_maps" / self.records[index]["file"]
        with np.load(path, allow_pickle=False) as data:
            return _read_grids(data)

    def roi_scores(self, index: int, name: str) -> np.ndarray:
        """Read one method's map inside the ROI, without the other arrays."""
        path = self.folder / "anomaly_maps" / self.records[index]["file"]
        with np.load(path, allow_pickle=False) as data:
            return data[name][data["roi"]]

    def __getitem__(self, index: int) -> SavedSlice:
        record = self.records[index]
        with np.load(self.folder / "anomaly_maps" / record["file"], allow_pickle=False) as data:
            return SavedSlice(
                record["name"], record["label"], data["original"], data["mask"], data["roi"],
                {name: data[name] for name in self.limits},
                _read_grids(data),
            )


def _read_grids(data: np.lib.npyio.NpzFile) -> dict[str, np.ndarray]:
    """Archives predating patch export return an empty dictionary."""
    return {name[5:]: data[name] for name in data.files if name.startswith("grid_")}
