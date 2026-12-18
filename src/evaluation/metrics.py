import numpy as np
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from src.config import Calibration


def calibrate(values: np.ndarray, config: Calibration, *, inplace: bool = False) -> dict[float, float]:
    """Partition only disposable local arrays in place."""
    if not values.size or not np.isfinite(values.min()) or not np.isfinite(values.max()):
        raise ValueError("Calibration requires finite healthy foreground scores")
    quantiles = sorted({config.threshold_quantile, *config.sensitivity_quantiles})
    return dict(zip(quantiles, np.quantile(values, quantiles, overwrite_input=inplace).tolist()))


def segmentation(truth: np.ndarray, predicted: np.ndarray) -> dict[str, float | int]:
    """Compute pooled binary metrics. Two empty masks have Dice one."""
    positives = int(truth.sum())
    negatives = truth.size - positives
    selected = int(predicted.sum())
    tp = int(np.count_nonzero(truth & predicted))
    fp, fn = selected - tp, positives - tp
    return binary_metrics(negatives - fp, fp, fn, tp)


def binary_metrics(tn: int, fp: int, fn: int, tp: int) -> dict[str, float | int]:
    """Share the same empty-mask conventions across reports and exploration."""
    positives, negatives, selected = tp + fn, tn + fp, tp + fp
    return {
        "dice": 2 * tp / (positives + selected) if positives + selected else 1.0,
        "precision": tp / selected if selected else 0.0,
        "recall": tp / positives if positives else 0.0,
        "fpr": fp / negatives if negatives else 0.0,
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }


def _plot_points(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Thin only the plotted curves, never the metric inputs."""
    stride = max(1, len(x) // 4000)
    indices = np.r_[np.arange(0, len(x) - 1, stride), len(x) - 1]
    return x[indices], y[indices]


def ranking(
    truth: np.ndarray, scores: np.ndarray, labels: np.ndarray, maxima: np.ndarray
) -> tuple[dict[str, float], dict[str, tuple[np.ndarray, np.ndarray]]]:
    """Evaluate every distinct score, preserving ties for the oracle Dice."""
    if not truth.any() or truth.all() or len(np.unique(labels)) != 2:
        raise ValueError("Ranking requires both classes at pixel and image level")
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite test scores")

    precision, recall, thresholds = precision_recall_curve(truth, scores)
    del thresholds
    # AP is the step integral, not trapezoidal area under the PR curve.
    ap = -np.sum(np.diff(recall) * precision[:-1])
    denom = precision + recall
    dice = np.divide(2 * precision * recall, denom, out=np.zeros_like(denom), where=denom > 0)
    oracle = float(dice.max())
    curves = {"precision_recall": _plot_points(recall, precision)}
    del precision, recall, denom, dice

    fpr, tpr, _ = roc_curve(truth, scores)
    curves["roc"] = _plot_points(fpr, tpr)
    metrics = {
        "pixel_ap": float(ap),
        "pixel_auroc": float(auc(fpr, tpr)),
        "oracle_test_dice": oracle,
        "image_ap": float(average_precision_score(labels, maxima)),
        "image_auroc": float(roc_auc_score(labels, maxima)),
    }
    return metrics, curves
