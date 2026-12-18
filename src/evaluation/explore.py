"""Read-only, CPU-only threshold exploration from saved test maps."""

import numpy as np
from sklearn.metrics import classification_report

from src.evaluation.scores import SavedScores, normalize


def counts(matrix: np.ndarray) -> dict:
    """Summarize a confusion matrix with true classes in rows."""
    tn, fp, fn, tp = map(int, matrix.ravel())
    denominator = 2 * tp + fp + fn
    return {
        "TP": tp, "TN": tn, "FP": fp, "FN": fn,
        "precision": tp / max(tp + fp, 1),
        "recall": tp / max(tp + fn, 1),
        "Dice": 2 * tp / denominator if denominator else 1.0,
    }


class Explorer:
    """Sort once by slice and true class. Slider changes only need binary searches."""

    def __init__(self, saved: SavedScores) -> None:
        self.saved = saved
        self.labels = np.array([item["label"] for item in saved.records])
        self.sorted_scores = {key: [] for key in saved.limits}
        for item in saved:
            for name, scores in item.maps.items():
                values = normalize(scores, saved.limits[name])
                self.sorted_scores[name].append((
                    np.sort(values[item.roi & ~item.mask]),
                    np.sort(values[item.roi & item.mask]),
                ))

    def matrices(
        self, method: str, thresholds: np.ndarray, min_tumor_pixels: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return [threshold, truth, prediction] counts for pixels and images."""
        if min_tumor_pixels < 1 or not np.all((0 <= thresholds) & (thresholds <= 1)):
            raise ValueError("Expected a positive pixel count and thresholds in [0, 1]")
        pixels = np.zeros((len(thresholds), 2, 2), dtype=np.int64)
        images = np.zeros_like(pixels)
        for label, groups in zip(self.labels, self.sorted_scores[method]):
            positives = np.zeros(len(thresholds), dtype=np.int64)
            for truth, scores in enumerate(groups):
                negative = np.searchsorted(scores, thresholds, side="right")
                pixels[:, truth, 0] += negative
                pixels[:, truth, 1] += len(scores) - negative
                positives += len(scores) - negative
            detected = positives >= min_tumor_pixels
            images[:, label, 0] += ~detected
            images[:, label, 1] += detected
        return pixels, images

    def show(self, method: str, pixel_threshold: float, min_tumor_pixels: int,
             index: int, curve_steps: int) -> None:
        """Render reports, curves and segmentation without writing any files."""
        import matplotlib.pyplot as plt

        grid = np.linspace(0, 1, curve_steps)
        thresholds = np.r_[pixel_threshold, grid]
        matrices = self.matrices(method, thresholds, min_tumor_pixels)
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
            curve.axvline(pixel_threshold, color="black", linestyle="--")
            curve.set(xlabel="Normalized pixel threshold", ylim=(-0.03, 1.03))
            curve.legend()
        fig.suptitle(f"{method} · Exploratory test results")
        plt.show()
        plt.close(fig)

        item = self.saved[index]
        scores = normalize(item.maps[method], self.saved.limits[method])
        predicted = (scores.astype(float) > pixel_threshold) & item.roi
        fig, axes = plt.subplots(1, 4, figsize=(11, 3), layout="constrained")
        for ax, image, title in zip(
            axes, (item.original, item.mask, scores, predicted),
            ("Original", "Ground truth", "Score", f"Prediction ({predicted.sum()} pixels)"),
        ):
            ax.imshow(image, cmap="inferno" if title == "Score" else "gray",
                      vmax=None if title == "Original" else 1, vmin=0)
            ax.axis("off")
            ax.set_title(title)
        fig.suptitle(f"{method} · {item.name}")
        plt.show()
        plt.close(fig)


def controls(folder: str) -> None:
    """Create independent controls for each method in Jupyter or Colab."""
    from IPython.display import display
    import ipywidgets as widgets
    from src.config import load_config

    saved = SavedScores(folder)
    explorer = Explorer(saved)
    cfg = load_config(saved.folder / "evaluation_config.yaml").evaluation.exploration
    for name in saved.limits:
        options = dict(continuous_update=False, style={"description_width": "initial"})
        threshold = widgets.FloatSlider(
            description="pixel_threshold", value=cfg.pixel_threshold, min=0, max=1,
            step=0.001, readout_format=".3f", **options,
        )
        minimum = widgets.BoundedIntText(
            description="min_tumor_pixels", min=1, value=cfg.min_tumor_pixels,
            max=max(r["width"] * r["height"] for r in saved.records), **options,
        )
        image = widgets.IntSlider(description="Slice", min=0, max=len(saved)-1, **options)
        output = widgets.interactive_output(explorer.show, {
            "method": widgets.fixed(name), "pixel_threshold": threshold,
            "min_tumor_pixels": minimum, "index": image,
            "curve_steps": widgets.fixed(cfg.curve_steps),
        })
        display(widgets.VBox([widgets.HTML(f"<b>{name}</b>"), threshold, minimum, image, output]))
