from pathlib import Path

import numpy as np
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
from tqdm.auto import tqdm

from src.evaluation.scores import SavedScores


def patch_statistics(grids: np.ndarray, covered: np.ndarray) -> dict[str, np.ndarray]:
    """Summarize raw [slice, row, column] scores across slices at each observed patch."""
    if grids.ndim != 3 or grids.shape[1:] != covered.shape or not len(grids) or not covered.any():
        raise ValueError("Expected nonempty patch grids and matching coverage")
    values = grids[:, covered].astype(np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite patch scores")

    # Each slice contributes one vote, divided equally among tied maxima.
    peaks = values == values.max(axis=1, keepdims=True)
    votes = peaks / peaks.sum(axis=1, keepdims=True)
    stats = {}
    for key, scores in (
        ("mean", values.mean(axis=0)),
        ("std", values.std(axis=0)),
        ("argmax_frequency", votes.mean(axis=0)),
    ):
        grid = np.full(covered.shape, np.nan)
        grid[covered] = scores
        stats[key] = grid
    return stats


def patch_summary(grids: list[dict[str, np.ndarray]], coverage: np.ndarray) -> dict[str, np.ndarray]:
    """Compare methods on the same test cohort. Old archives have no patch scores."""
    if not any(grids):
        return {}
    methods = list(grids[0])
    if any(set(item) != set(methods) for item in grids):
        raise ValueError("Incomplete patch grids across test slices")
    summary = {}
    for method in methods:
        covered = coverage > 0 if method == "JEPA" else np.ones_like(coverage, dtype=bool)
        values = np.stack([item[method] for item in grids])
        for key, grid in patch_statistics(values, covered).items():
            summary[f"{method}_{key}"] = grid
    return summary


def load_patch_statistics(folder: str | Path) -> dict[str, np.ndarray]:
    """Load cached maps or compute them on CPU from earlier raw grid exports."""
    folder = Path(folder)
    cache = folder / "patch_statistics.npz"
    if cache.exists():
        with np.load(cache, allow_pickle=False) as data:
            return dict(data)
    saved = SavedScores(folder)
    if not len(saved) or not saved.grids(0):
        return {}
    grids = [saved.grids(i) for i in tqdm(range(len(saved)), desc="Read patch grids")]
    return patch_summary(grids, np.load(folder / "coverage.npy"))


def _plot_points(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Thin only the plotted curves, never the metric inputs."""
    stride = max(1, len(x) // 4000)
    indices = np.r_[np.arange(0, len(x) - 1, stride), len(x) - 1]
    return x[indices], y[indices]


def ranking(
    truth: np.ndarray | None, scores: np.ndarray | None, labels: np.ndarray, maxima: np.ndarray
) -> tuple[dict[str, float | None], dict[str, tuple[np.ndarray, np.ndarray]]]:
    """Rank ROI pixels and slice maxima before thinning the plotted curves.

    Without pixel annotations (truth is None, e.g. LAG), only image metrics are computed.
    """
    if truth is None:
        if len(np.unique(labels)) != 2:
            raise ValueError("Ranking requires both classes at image level")
        return {
            "pixel_auroc": None,
            "image_auroc": float(roc_auc_score(labels, maxima)),
            "pixel_ap": None,
            "image_ap": float(average_precision_score(labels, maxima)),
        }, {}
    if not truth.any() or truth.all() or len(np.unique(labels)) != 2:
        raise ValueError("Ranking requires both classes at pixel and image level")
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite test scores")

    precision, recall, thresholds = precision_recall_curve(truth, scores)
    del thresholds
    # AP is the step integral, not trapezoidal area under the PR curve.
    ap = -np.sum(np.diff(recall) * precision[:-1])
    curves = {"precision_recall": _plot_points(recall, precision)}
    del precision, recall

    fpr, tpr, _ = roc_curve(truth, scores)
    curves["roc"] = _plot_points(fpr, tpr)
    metrics = {
        "pixel_auroc": float(auc(fpr, tpr)),
        "image_auroc": float(roc_auc_score(labels, maxima)),
        "pixel_ap": float(ap),
        "image_ap": float(average_precision_score(labels, maxima)),
    }
    return metrics, curves
