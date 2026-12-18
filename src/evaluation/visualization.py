from pathlib import Path
from random import Random

import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from src.evaluation.data import Slice
from src.evaluation.scores import METHODS

COLORS = ("#007785", "#bf492e")
Example = tuple[Slice, dict[str, np.ndarray]]


def select_examples(labels: list[int], count: int, seed: int) -> list[int]:
    """Alternate randomly shuffled normal and tumor examples without replacement."""
    rng = Random(seed)
    groups = [[i for i, label in enumerate(labels) if label == v] for v in (0, 1)]
    for group in groups:
        rng.shuffle(group)
    chosen = []
    for i in range(min(count, len(labels))):
        group = groups[i % 2] or groups[1 - i % 2]
        chosen.append(group.pop())
    return chosen


def coverage_figure(counts: np.ndarray) -> Figure:
    """Show the number of predictions at every grid location."""
    fig = Figure(figsize=(6, 5), layout="constrained")
    ax = fig.subplots()
    image = ax.imshow(counts, cmap="viridis", vmin=0)
    fig.colorbar(image, ax=ax, label="Predictions per patch")
    ax.set(title="JEPA mask coverage", xlabel="Patch column", ylabel="Patch row")
    return fig


def comparison(
    examples: list[tuple[str, Example]], thresholds: dict[str, float], path: Path
) -> None:
    """Use one fixed color scale per method across all slices."""
    titles = ["Original MRI", "Ground truth", "K-Means score", "K-Means mask", "JEPA score", "JEPA mask"]
    fig = Figure(figsize=(13, 2.15 * len(examples) + 0.6), layout="constrained")
    axes = fig.subplots(len(examples), 6, squeeze=False)
    for row, (label, (sample, maps)) in zip(axes, examples):
        row[0].imshow(sample.original, cmap="gray")
        row[0].set_ylabel(label, fontsize=9)
        row[1].imshow(sample.mask, cmap="gray", vmin=0, vmax=1)
        for col, method in zip((2, 4), METHODS):
            cutoff = thresholds[method]
            row[col].imshow(maps[method], cmap="inferno", vmin=0, vmax=2 * cutoff)
            row[col + 1].imshow(maps[method] > np.float64(cutoff), cmap="gray", vmin=0, vmax=1)
        for ax in row:
            ax.set(xticks=[], yticks=[])
    for ax, title in zip(axes[0], titles):
        ax.set_title(title, fontsize=11, weight="bold")
    fig.supxlabel("Heatmaps run from black (0) to yellow (2 × healthy cutoff). White denotes positive pixels.", fontsize=10)
    fig.savefig(path, dpi=300)


def distribution(truth: np.ndarray, scores: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Bin raw scores for display without keeping the test set in the figure."""
    bins = np.histogram_bin_edges(scores, bins=100)
    return [np.histogram(scores[truth == label], bins=bins, density=True) for label in (0, 1)]


def plot_results(folder: Path, curves: dict, histograms: dict, sensitivity: list[dict]) -> None:
    """Export pixel ranking, calibration sensitivity and class distributions."""
    plots = [
        ("precision_recall", "Pixel precision–recall", "Recall", "Precision"),
        ("roc", "Pixel ROC", "False positive rate", "True positive rate"),
        ("dice_vs_quantile", "Global Dice at healthy cutoffs", "Healthy quantile", "Dice"),
    ]
    for key, title, xlabel, ylabel in plots:
        fig = Figure(figsize=(6, 4.5), layout="constrained")
        ax = fig.subplots()
        for method, color in zip(METHODS, COLORS):
            if key == "dice_vs_quantile":
                rows = [r for r in sensitivity if r["method"] == method]
                x, y = [r["quantile"] for r in rows], [r["dice"] for r in rows]
                ax.plot(x, y, "o-", label=method, color=color)
            else:
                x, y = curves[method][key]
                ax.plot(x, y, label=method, color=color, linewidth=2)
        if key == "roc":
            ax.plot([0, 1], [0, 1], "--", color="0.6")
        ax.set(title=title, xlabel=xlabel, ylabel=ylabel, ylim=(-0.02, 1.03))
        ax.grid(alpha=0.2)
        ax.legend()
        fig.savefig(folder / f"{key}.png", dpi=300)

    fig = Figure(figsize=(10, 4), layout="constrained")
    for ax, method in zip(fig.subplots(1, 2), METHODS):
        for (density, edges), color in zip(histograms[method], COLORS):
            ax.stairs(density, edges, fill=True, alpha=0.6, color=color)
        ax.set(title=method, xlabel="Anomaly score", ylabel="Density")
        ax.legend(handles=[Patch(color=c, label=l) for c, l in zip(COLORS, ["Normal pixels", "Tumor pixels"])])
    fig.savefig(folder / "score_distributions.png", dpi=300)
