"""Read-only segmentation diagnostics from saved CPU scores."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import CalibrationSource, load_config
from src.evaluation.calibration import Reference
from src.evaluation.explore import Explorer, counts
from src.evaluation.scores import SavedScores, SavedSlice, normalize

GROUPS = ("Failed", "Poor", "Partial", "Good")


def recall_group(recall: float) -> str:
    """Assign the lower endpoint of each interval to the higher group."""
    return GROUPS[np.searchsorted([0.05, 0.40, 0.75], recall, side="right")]


def sample_indices(groups: pd.Series, group: str, n: int, rng: np.random.Generator) -> list[int]:
    """Sample without replacement. In all mode, take turns across nonempty groups."""
    if n < 1 or group not in (*GROUPS, "all", "random"):
        raise ValueError("Select a valid group and a positive sample size")
    if group == "random":
        return rng.permutation(groups.index)[:n].tolist()
    names = GROUPS if group == "all" else (group,)
    pools = [rng.permutation(groups.index[groups == name]).tolist() for name in names]
    selected = []
    while any(pools) and len(selected) < n:
        for pool in pools:
            if pool and len(selected) < n:
                selected.append(pool.pop())
    return selected


def error_map(truth: np.ndarray, predicted: np.ndarray) -> np.ndarray:
    """Encode FP, TP and FN in the red, green and blue channels respectively."""
    return np.stack((predicted & ~truth, predicted & truth, truth & ~predicted), axis=-1).astype(float)


class SegmentationAnalysis:
    """Keep local indexes and the current sample across changes of operating point."""

    def __init__(self, saved: SavedScores, method: str, pixel_quantile: float | None,
                 calibration_source: CalibrationSource | None) -> None:
        settings = load_config(saved.folder / "evaluation_config.yaml").evaluation
        self.options = settings.exploration
        self.source = calibration_source or settings.calibration.source
        self.saved = saved
        self.references: dict[str, Reference] = {}
        self.sample: dict[int, SavedSlice] = {}
        self.minimum = self.options.min_tumor_pixels
        self.method = method
        self.quantile = settings.calibration.threshold_quantile if pixel_quantile is None else pixel_quantile
        self._reference(method)
        self.index = Explorer(saved)
        self.update(method, self.quantile, self.minimum)
        self.refresh_groups()

    def _reference(self, method: str) -> Reference:
        """Build each method's local index at most once."""
        if method not in self.saved.limits:
            raise ValueError(f"Unknown method: {method}")
        if method not in self.references:
            self.references[method] = Reference(self.saved.folder, method, self.source)
        return self.references[method]

    def update(self, method: str, pixel_quantile: float, min_tumor_pixels: int) -> None:
        """Update metrics without changing the displayed sample or selection pools."""
        if min_tumor_pixels < 1 or not 0 < pixel_quantile < 1:
            raise ValueError("Expected a positive pixel minimum and a quantile in (0, 1)")
        ref = self._reference(method)
        self.threshold = float(ref.thresholds(np.array([pixel_quantile]))[0])
        self.method, self.quantile, self.minimum = method, pixel_quantile, min_tumor_pixels
        matrices = self.index.per_slice(method, np.array([self.threshold]))[:, 0]
        rows = []
        for record, matrix in zip(self.saved.records, matrices):
            stats = counts(matrix)
            size = stats["TP"] + stats["FN"]
            rows.append({
                "slice": record["name"], "label": record["label"], **stats,
                "tumor_pixels": size, "tumor_fraction": size / (record["height"] * record["width"]),
                "group": recall_group(stats["recall"]) if record["label"] else "Normal",
                "predicted_label": int(stats["TP"] + stats["FP"] >= min_tumor_pixels),
            })
        self.df = pd.DataFrame(rows)

    def refresh_groups(self) -> None:
        """Freeze sampling groups at the current operating point."""
        self.groups = self.df["group"].copy()

    def select(self, group: str, n: int, rng: np.random.Generator) -> None:
        """Read only newly selected slices. Each file contains both methods."""
        indices = sample_indices(self.groups, group, n, rng)
        self.sample = {i: self.sample[i] if i in self.sample else self.saved[i] for i in indices}

    def _status(self) -> None:
        """Show the raw operating point and empirical false-positive rates."""
        print(f"{self.method} | {self.source} | q={self.quantile:.4f} | raw score > {self.threshold:.8g}")
        rates = self._reference(self.method).above(np.array([-np.inf, self.threshold]))
        for split, (total, positives) in rates.items():
            print(f"Healthy {split} pixel FPR: {positives / total:.4%}")

    def summary(self) -> pd.DataFrame:
        """Report macro statistics on tumor slices only, including zero Dice."""
        self._status()
        tumors = self.df[self.df.label == 1]
        print(f"Tumor slices: {len(tumors)} | mean Dice {tumors.Dice.mean():.4f} | "
              f"median {tumors.Dice.median():.4f} | zero Dice {(tumors.Dice == 0).mean():.2%}")
        grouped = tumors.groupby("group")
        table = grouped[["precision", "recall", "Dice", "tumor_pixels"]].agg(["mean", "median"])
        table.columns = ["_".join(pair) for pair in table.columns]
        table = table.reindex(GROUPS)
        table.insert(0, "slices", grouped.size().reindex(GROUPS, fill_value=0))
        table.insert(1, "percent", 100 * table.slices / max(len(tumors), 1))
        return table

    def _reports(self) -> None:
        """Compute both classification levels at exactly the selected quantile."""
        grid = np.linspace(*self.options.quantile_range, self.options.curve_steps)
        thresholds = self._reference(self.method).thresholds(np.r_[self.quantile, grid])
        self.index.report(self.method, grid, thresholds, self.quantile, self.minimum)

    def plot_statistics(self) -> None:
        """Contrast lesion size, healthy drift and raw test class overlap."""
        tumors = self.df[self.df.label == 1]
        fig, axes = plt.subplots(2, 3, figsize=(15, 7), layout="constrained")
        hist, scatter, healthy, density, absolute, _ = axes.flat
        hist.hist(tumors.Dice, bins=np.linspace(0, 1, 26))
        hist.set(xlabel="Tumor slice Dice", ylabel="Slices")
        scatter.scatter(tumors.tumor_pixels, tumors.Dice, alpha=0.4, s=12)
        scatter.set(xlabel="Tumor size (pixels)", ylabel="Dice")
        ref = self._reference(self.method)
        limits = self.saved.limits[self.method]
        low, high = limits["min"], limits["max"]
        for values in (ref.values, ref.other):
            if values is not None:
                low, high = min(low, float(values[0])), max(high, float(values[-1]))
        edges = np.linspace(low, high if high > low else low + 1, 121)
        edges[0] = np.nextafter(edges[0], -np.inf)
        for split, above in ref.above(edges).items():
            healthy.stairs(-np.diff(above) / above[0], edges, label=split)
        healthy.set(title="Healthy reference", ylabel="Fraction per bin")
        for label, name in enumerate(("Normal", "Tumor")):
            bins = sum(np.diff(pair[label].searchsorted(edges, side="right"))
                       for pair in self.index.sorted_scores[self.method])
            density.stairs(bins / max(bins.sum(), 1), edges, label=name)
            absolute.stairs(bins, edges, label=name)
        density.set(title="Test by true pixel class", ylabel="Fraction per class per bin")
        absolute.set(title="Test pixel counts", ylabel="Pixels", yscale="log")
        for ax in (healthy, density, absolute):
            ax.axvline(self.threshold, color="black", ls="--", label=f"q={self.quantile:.4f}")
            ax.set_xlabel("Raw anomaly score")
            ax.legend()
        group = axes[1, 2]
        group.bar(GROUPS, tumors.group.value_counts().reindex(GROUPS, fill_value=0))
        group.set(ylabel="Tumor slices", xlabel="Recall group")
        fig.suptitle(f"{self.method} | Exploratory test analysis")
        plt.show()
        plt.close(fig)
        self._reports()

    def prediction(self, item: SavedSlice) -> np.ndarray:
        """Use raw scores and a strict comparison, independently of image classification."""
        return (item.maps[self.method].astype(float) > self.threshold) & item.roi

    def _draw(self) -> None:
        """Render the cached rows with a fixed test-wide heatmap scale."""
        if not self.sample:
            print("No slices in this group.")
            return
        fig, axes = plt.subplots(len(self.sample), 5, squeeze=False,
                                 figsize=(14, 3 * len(self.sample)), layout="constrained")
        for row, (i, item) in zip(axes, self.sample.items()):
            stats = self.df.loc[i]
            score = normalize(item.maps[self.method], self.saved.limits[self.method])
            pred = self.prediction(item)
            row[0].imshow(item.original, cmap="gray")
            row[1].imshow(item.mask, cmap="gray", vmin=0, vmax=1)
            row[2].imshow(score, cmap="inferno", vmin=0, vmax=1)
            row[3].imshow(pred, cmap="gray", vmin=0, vmax=1)
            row[4].imshow(error_map(item.mask & item.roi, pred))
            for ax in row:
                ax.set(xticks=[], yticks=[])
            row[0].set_xlabel(f"{item.name}\n{stats.group} | {stats.tumor_pixels} tumor pixels", fontsize=9)
            row[2].set_xlabel(f"P {stats.precision:.3f} | R {stats.recall:.3f} | Dice {stats.Dice:.3f}")
            row[3].set_xlabel(f"{pred.sum()} pixels | " + ("Tumor" if stats.predicted_label else "Normal"))
        for ax, title in zip(axes[0], ("MRI", "Ground truth", self.method, "Prediction", "TP green / FP red / FN blue")):
            ax.set_title(title, fontsize=11)
        plt.show()
        plt.close(fig)

    def visualize(self, group: str = "Failed", n: int = 5, seed: int | None = None) -> None:
        """Sample from current groups for a standalone figure."""
        self.refresh_groups()
        self.select(group, n, np.random.default_rng(seed))
        self._status()
        self._draw()

    def interactive(self, group: str = "random", n: int = 10, seed: int | None = None) -> None:
        """Keep displayed slices pinned while changing the model or operating point."""
        import ipywidgets as w
        from IPython.display import display

        options = dict(continuous_update=False, style={"description_width": "initial"})
        method = w.Dropdown(options=list(self.saved.limits), value=self.method, description="Method")
        category = w.Dropdown(options=(*GROUPS, "all", "random"), value=group, description="Group")
        number = w.BoundedIntText(value=n, min=1, max=len(self.saved), description="Images", **options)
        seed_box = w.Text(value=str(seed), description="Seed", **options)
        low, high = self.options.quantile_range
        quantile = w.FloatSlider(value=self.quantile, min=min(low, self.quantile), max=max(high, self.quantile),
                                 step=0.0001, readout_format=".4f", description="pixel_quantile", **options)
        minimum = w.BoundedIntText(value=self.minimum, min=1, description="min_tumor_pixels",
                                   max=max(r["width"] * r["height"] for r in self.saved.records), **options)
        resample = w.Button(description="Resample")
        refresh = w.Button(description="Refresh groups")
        output = w.Output()
        rng = np.random.default_rng(seed)

        @output.capture(clear_output=True, wait=True)
        def redraw(change: object = None) -> None:
            self.update(method.value, quantile.value, minimum.value)
            display(self.summary())
            self._draw()
            self._reports()

        def sample(change: object = None) -> None:
            self.select(category.value, number.value, rng)
            redraw()

        def reset_seed(change: object) -> None:
            nonlocal rng
            value = seed_box.value.strip().lower()
            if value not in ("", "none") and not value.isdecimal():
                seed_box.value = "None"
                return
            rng = np.random.default_rng(int(value) if value.isdecimal() else None)
            sample()

        def regroup(button: object) -> None:
            self.refresh_groups()
            sample()

        for widget in (method, quantile, minimum):
            widget.observe(redraw, names="value")
        for widget in (category, number):
            widget.observe(sample, names="value")
        seed_box.observe(reset_seed, names="value")
        resample.on_click(sample)
        refresh.on_click(regroup)
        display(w.VBox([method, category, number, seed_box, quantile, minimum,
                        w.HBox([resample, refresh]), output]))
        regroup(refresh)


def analyze_segmentation(
    output_dir: str | Path, method: str = "JEPA", pixel_quantile: float | None = None,
    calibration_source: CalibrationSource | None = None,
) -> SegmentationAnalysis:
    """Open an existing evaluation without a model, dataset or GPU."""
    return SegmentationAnalysis(SavedScores(output_dir), method, pixel_quantile, calibration_source)
