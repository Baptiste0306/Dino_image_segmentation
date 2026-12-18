import json
from pathlib import Path

import matplotlib
import numpy as np
import pytest
import yaml

matplotlib.use("Agg")

from src.config import load_config
from src.evaluation.calibration import Reference, missing_references
from src.evaluation.qualitative import analyze_segmentation, error_map, recall_group
from src.evaluation.scores import SavedScores


@pytest.fixture
def saved(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Small raw maps with a tied cutoff, one ignored pixel and a normal slice."""
    monkeypatch.setattr("matplotlib.pyplot.show", lambda: None)
    cfg = load_config().model_dump()
    cfg["evaluation"]["calibration"].pop("source")
    cfg["evaluation"]["exploration"].pop("quantile_range")
    cfg["evaluation"]["exploration"]["pixel_threshold"] = 0.5
    (tmp_path / "evaluation_config.yaml").write_text(yaml.safe_dump(cfg))
    limits = {"JEPA": {"min": 0, "max": 100}, "K-Means": {"min": 0, "max": 200}}
    (tmp_path / "normalization.json").write_text(json.dumps(limits))
    for method, scale in zip(limits, [1, 2]):
        np.save(tmp_path / f"train_{method}.npy", np.arange(90, dtype="f") * scale)
        np.save(tmp_path / f"validation_{method}.npy", np.arange(90, 101, dtype="f") * scale)
    records = []
    folder = tmp_path / "anomaly_maps"
    folder.mkdir()
    for i, label in enumerate([0, 1, 1]):
        records.append(dict(name=str(i), file=f"{i}.npz", height=2, width=3, label=label))
        scores = np.array([[99, 100, 100], [100, 90, 91]], dtype="f")
        mask = np.zeros_like(scores, dtype=bool)
        if label:
            mask[0, :2] = True
        if i == 2:
            scores[0, 1] = 92
        roi = np.ones_like(mask)
        roi[0, 2] = False
        np.savez(folder / f"{i}.npz", original=scores, roi=roi, mask=mask,
                 **{"JEPA": scores, "K-Means": scores * 2})
    (tmp_path / "scores_manifest.json").write_text(json.dumps(records))
    return tmp_path


@pytest.mark.parametrize("source", ["train", "validation", "train_validation"])
def test_reference(saved: Path, source: str) -> None:
    ref = Reference(saved, "JEPA", source)
    q = np.array([0.9, 0.975, 0.99, 0.9999])
    values = np.arange(101, dtype="f")
    samples = {"train": values[:90], "validation": values[90:], "train_validation": values}
    np.testing.assert_allclose(ref.thresholds(q), np.quantile(samples[source], q))
    edges = np.array([0., 89.99999999, 98., 99.9999999, 100.])
    for split, counts in ref.above(edges).items():
        np.testing.assert_array_equal(counts, [(samples[split].astype(float) > x).sum() for x in edges])
    assert not missing_references(saved)
    with pytest.raises(ValueError):
        Reference(saved, "JEPA", "test")


def test_groups_and_errors() -> None:
    assert [recall_group(r) for r in [0, .05, .40, .75, 1]] == ["Failed", "Poor", "Partial", "Good", "Good"]
    np.testing.assert_equal(error_map(np.array([1, 0, 1], bool), np.array([1, 1, 0], bool)),
                            [[0, 1, 0], [1, 0, 0], [0, 0, 1]])


def test_analysis(saved: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    analysis = analyze_segmentation(saved)
    assert analysis.threshold == 99
    assert analysis.df.group.tolist() == ["Normal", "Partial", "Failed"]
    row = analysis.df.iloc[1]
    assert (row.TP, row.FP, row.FN, row.Dice, row.tumor_fraction) == (1, 1, 1, 0.5, 2/6)
    table = analysis.summary()
    assert table.slices.sum() == 2 and table.loc["Failed", "percent"] == 50
    analysis.plot_statistics()
    analysis.visualize("all", 4, seed=7)
    assert set(analysis.sample) == {1, 2}
    analysis.select("random", 3, np.random.default_rng(42))
    sample = analysis.sample
    before = analysis.prediction(sample[1])

    def no_reads(*args):
        pytest.fail("Slider changes must reuse the selected maps")

    monkeypatch.setattr(SavedScores, "__getitem__", no_reads)
    analysis.update("JEPA", .99, 3)
    assert analysis.df.predicted_label.sum() == 0
    np.testing.assert_equal(before, analysis.prediction(sample[1]))
    analysis.update("K-Means", .90, 1)
    assert analysis.threshold == 180 and analysis.sample is sample
    assert analysis.groups[1] == "Partial" and analysis.df.group[1] == "Good"
    analysis.refresh_groups()
    assert analysis.groups[1] == "Good"
    for i, item in sample.items():
        pred = analysis.prediction(item)
        assert pred.sum() == analysis.df.loc[i, "TP"] + analysis.df.loc[i, "FP"]


def test_widgets(saved: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import IPython.display
    import ipywidgets as w

    outputs = []
    monkeypatch.setattr(IPython.display, "display", outputs.append)
    analysis = analyze_segmentation(saved)
    analysis.interactive(n=2, seed=12)
    panel = next(obj for obj in outputs if isinstance(obj, w.VBox))
    sample = analysis.sample
    panel.children[4].value = .95
    panel.children[0].value = "K-Means"
    assert analysis.sample is sample and analysis.threshold == 190
    assert not panel.children[4].continuous_update
