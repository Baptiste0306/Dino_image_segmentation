from pathlib import Path
from random import Random

import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from src.evaluation.scores import SavedScores, normalize

COLORS = ("#007785", "#bf492e")  # normal / tumor pixels
METHOD_COLORS = ("#007785", "#bf492e", "#6a4c93", "#e09f3e")


def coverage_figure(counts: np.ndarray) -> Figure:
    """Show the number of predictions at every grid location."""
    fig = Figure(figsize=(6, 5), layout="constrained")
    ax = fig.subplots()
    image = ax.imshow(counts, cmap="viridis", vmin=0)
    fig.colorbar(image, ax=ax, label="Predictions per patch")
    ax.set(title="JEPA mask coverage", xlabel="Patch column", ylabel="Patch row")
    return fig


def patch_figure(stats: dict[str, np.ndarray]) -> Figure:
    """Show raw spatial statistics with one common percentage scale for maxima."""
    methods = [key[:-len("_mean")] for key in stats if key.endswith("_mean")]
    fig = Figure(figsize=(14, 4 * len(methods)), layout="constrained")
    axes = fig.subplots(len(methods), 3, squeeze=False)
    columns = (("mean", "Mean score"), ("std", "Standard deviation"),
               ("argmax_frequency", "Maximum frequency (%)"))
    peak = max(np.nanmax(stats[f"{name}_argmax_frequency"]) for name in methods)
    for row, method in zip(axes, methods):
        for ax, (key, title) in zip(row, columns):
            scores = stats[f"{method}_{key}"]
            frequency = key == "argmax_frequency"
            ax.set_facecolor("lightgray")
            image = ax.imshow(scores * 100 if frequency else scores, interpolation="nearest",
                              cmap="viridis", vmin=0, vmax=100 * peak if frequency else None)
            fig.colorbar(image, ax=ax, shrink=0.8)
            ax.set(title=f"{method} | {title}", xlabel="Patch column", ylabel="Patch row")
    fig.supxlabel("Raw test patch scores before interpolation and smoothing. Gray = never predicted.",
                  fontsize=10)
    return fig


def random_slices(folder: str | Path, n: int = 5, seed: int | None = None) -> Figure:
    """Read only the sampled files. Pass a seed to reproduce the same rows."""
    saved = SavedScores(folder)
    if n < 1 or not len(saved):
        raise ValueError("Select at least one slice from a nonempty evaluation")
    indices = Random(seed).sample(range(len(saved)), min(n, len(saved)))
    methods = list(saved.limits)
    fig = Figure(figsize=(2.75 * (2 + len(methods)), 2.6 * len(indices) + 0.6), layout="constrained")
    axes = fig.subplots(len(indices), 2 + len(methods), squeeze=False)
    for row, index in zip(axes, indices):
        item = saved[index]
        row[0].imshow(item.original, cmap="gray")
        row[0].set_xlabel(item.name, fontsize=8)
        row[1].imshow(item.mask, cmap="gray", vmin=0, vmax=1)
        for ax, name in zip(row[2:], methods):
            scores = normalize(item.maps[name], saved.limits[name])
            ax.imshow(scores, cmap="inferno", vmin=0, vmax=1)
        for ax in row:
            ax.set(xticks=[], yticks=[])
    for ax, title in zip(axes[0], ["Original image", "Ground truth"] + [f"{m} score" for m in methods]):
        ax.set_title(title, fontsize=11, weight="bold")
    fig.supxlabel("Scores use a fixed 0–1 scale per method across the test set.", fontsize=10)
    return fig


def distribution(truth: np.ndarray, scores: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Bin normalized scores for display without keeping the test set in the figure."""
    bins = np.histogram_bin_edges(scores, bins=100)
    return [np.histogram(scores[truth == label], bins=bins, density=True) for label in (0, 1)]


def plot_results(folder: Path, curves: dict, histograms: dict) -> None:
    """Export pixel ranking and class distributions."""
    plots = [
        ("precision_recall", "Pixel precision–recall", "Recall", "Precision"),
        ("roc", "Pixel ROC", "False positive rate", "True positive rate"),
    ]
    for key, title, xlabel, ylabel in plots:
        fig = Figure(figsize=(6, 4.5), layout="constrained")
        ax = fig.subplots()
        for method, color in zip(curves, METHOD_COLORS):
            x, y = curves[method][key]
            ax.plot(x, y, label=method, color=color, linewidth=2)
        if key == "roc":
            ax.plot([0, 1], [0, 1], "--", color="0.6")
        ax.set(title=title, xlabel=xlabel, ylabel=ylabel, ylim=(-0.02, 1.03))
        ax.grid(alpha=0.2)
        ax.legend()
        fig.savefig(folder / f"{key}.png", dpi=300)

    fig = Figure(figsize=(5 * len(histograms), 4), layout="constrained")
    for ax, method in zip(fig.subplots(1, len(histograms), squeeze=False)[0], histograms):
        for (density, edges), color in zip(histograms[method], COLORS):
            ax.stairs(density, edges, fill=True, alpha=0.6, color=color)
        ax.set(title=method, xlabel="Anomaly score", ylabel="Density")
        ax.legend(handles=[Patch(color=c, label=l) for c, l in zip(COLORS, ["Normal pixels", "Tumor pixels"])])
    fig.savefig(folder / "score_distributions.png", dpi=300)
