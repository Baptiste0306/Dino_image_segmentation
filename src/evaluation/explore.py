"""Read-only, CPU-only threshold exploration from saved test maps."""

import numpy as np
from sklearn.metrics import classification_report

from src.evaluation.calibration import local_array, score_cutoffs
from src.evaluation.metrics import binary_metrics
from src.evaluation.scores import SavedScores


def counts(matrix: np.ndarray) -> dict:
    """Summarize a confusion matrix with true classes in rows."""
    stats = binary_metrics(*map(int, matrix.ravel()))
    names = {"tp": "TP", "tn": "TN", "fp": "FP", "fn": "FN", "dice": "Dice"}
    return {names.get(key, key): value for key, value in stats.items()}


class Explorer:
    """Sort once by slice and true class. Slider changes only need binary searches."""

    def __init__(self, saved: SavedScores) -> None:
        self.saved = saved
        self.labels = np.array([item["label"] for item in saved.records])
        self.sorted_scores = {key: [] for key in saved.limits}
        size = sum(r["height"] * r["width"] for r in saved.records)
        storage = {name: local_array(size, np.float32) for name in saved.limits}
        offset = 0
        for item in saved:
            normal, tumor = item.roi & ~item.mask, item.roi & item.mask
            middle = offset + int(normal.sum())
            end = middle + int(tumor.sum())
            for name, scores in item.maps.items():
                values = storage[name]
                values[offset:middle] = np.sort(scores[normal])
                values[middle:end] = np.sort(scores[tumor])
                self.sorted_scores[name].append((values[offset:middle], values[middle:end]))
            offset = end

    def per_slice(self, method: str, thresholds: np.ndarray) -> np.ndarray:
        """Return [slice, raw cutoff, truth, prediction] counts. Ties are negative."""
        result = np.empty((len(self.labels), len(thresholds), 2, 2), dtype=np.int64)
        thresholds = score_cutoffs(thresholds, np.dtype("float32"))
        for i, groups in enumerate(self.sorted_scores[method]):
            for truth, scores in enumerate(groups):
                negative = scores.searchsorted(thresholds, side="right")
                result[i, :, truth, 0] = negative
                result[i, :, truth, 1] = len(scores) - negative
        return result

    def matrices(
        self, method: str, thresholds: np.ndarray, min_tumor_pixels: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Only the image decision uses the minimum positive count."""
        if min_tumor_pixels < 1:
            raise ValueError("Expected a positive pixel count")
        slices = self.per_slice(method, thresholds)
        detected = slices[:, :, :, 1].sum(axis=2) >= min_tumor_pixels
        pixels = slices.sum(axis=0)
        images = np.zeros_like(pixels)
        for label in (0, 1):
            subset = detected[self.labels == label]
            images[:, label, 1] = subset.sum(axis=0)
            images[:, label, 0] = len(subset) - images[:, label, 1]
        return pixels, images

    def report(self, method: str, grid: np.ndarray, thresholds: np.ndarray,
               quantile: float, minimum: int) -> None:
        """Display weighted reports and curves without expanding pixel labels."""
        import matplotlib.pyplot as plt

        matrices = self.matrices(method, thresholds, minimum)
        fig, axes = plt.subplots(2, 2, figsize=(10, 6), layout="constrained")
        for (ax, curve), level, series in zip(axes, ("Pixel", "Image"), matrices):
            matrix = series[0]
            print(level, counts(matrix))
            # Four weighted observations reproduce the full report without expanding pixels.
            print(classification_report(
                [0, 0, 1, 1], [0, 1, 0, 1], sample_weight=matrix.ravel(),
                target_names=["Normal", "Tumor"], digits=4, zero_division=0,
            ))
            ax.imshow(matrix, cmap="Blues")
            for (i, j), value in np.ndenumerate(matrix):
                ax.text(j, i, f"{value:,}", ha="center", va="center",
                        color="white" if value > matrix.max() / 2 else "black")
            ax.set(title=level, xticks=[0, 1], yticks=[0, 1], xlabel="Prediction", ylabel="Truth")
            points = [counts(m) for m in series[1:]]
            for metric in ("precision", "recall", "Dice"):
                curve.plot(grid, [p[metric] for p in points], label=metric)
            curve.axvline(quantile, color="black", linestyle="--")
            curve.set(xlabel="Healthy pixel quantile", ylim=(-0.03, 1.03))
            curve.legend()
        fig.suptitle(f"{method} · Exploratory test results")
        plt.show()
        plt.close(fig)


def controls(folder: str) -> None:
    """Open the same quantile explorer as the evaluation notebook."""
    from src.evaluation.qualitative import analyze_segmentation

    analyze_segmentation(folder).interactive()
