import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml
from PIL import Image
from pydantic import ValidationError
from transformers import DINOv3ViTConfig, DINOv3ViTModel

from src.baselines.kmeans import KMeansAnomalyDetector
from src.config import Config, load_config
from src.data.dataset import build_dataloaders
from src.evaluation.borders import compare_borders
from src.evaluation.data import test_dataset as read_test
from src.evaluation.scores import SavedScores, normalize
from src.evaluation.evaluate import _save_scores, evaluate, evaluate_saved
from src.evaluation.metrics import load_patch_statistics, patch_summary, ranking
from src.evaluation.visualization import random_slices
from src.inference.anomaly_maps import foreground, restore_map
from src.inference.jepa import JEPAInference, make_masks
from src.training.train import _split_digest, build_models


def test_evaluation_config() -> None:
    data = load_config().model_dump()
    snapshot = load_config().model_dump()
    snapshot["evaluation"] = {"save_anomaly_maps": False}
    assert Config.model_validate(snapshot).evaluation == load_config().evaluation
    data["evaluation"].update(calibration={"source": "train_validation"}, exploration={"pixel_threshold": 0.5})
    assert Config.model_validate(data).evaluation == load_config().evaluation
    data["evaluation"]["batch_size"] = 0
    with pytest.raises(ValidationError):
        Config.model_validate(data)


def test_distances() -> None:
    centers = torch.tensor([[0., 0.], [6., 8.]])
    points = torch.tensor([[[0., 0.], [3., 4.], [6., 7.], [6., 8.]]])
    scores = KMeansAnomalyDetector(centers).score(points)
    torch.testing.assert_close(scores, torch.tensor([[[0., 5.], [1., 0.]]]))


def test_masks_and_errors() -> None:
    """Compare vectorized errors against a patch-by-patch reference."""
    cfg = load_config()
    pairs = make_masks(cfg)
    flat = torch.cat([target for target, _ in pairs])
    # Reference sequence from MADJEPA 61fa996, Torch sizes and Python pixel offsets.
    assert hashlib.sha256(bytes(flat.tolist())).hexdigest() == (
        "f80e2ef146ab66207a180b544c4034621ef77247e8d73df02648723a62a0fd8c"
    )
    coverage = torch.bincount(flat, minlength=196)
    assert coverage.sum() == 997
    assert (coverage == 0).nonzero().flatten().tolist() == [0, 13, 14, 28, 182, 183, 184, 185, 186, 187]
    initial = torch.arange(196).view(14, 14)[:13, :13].flatten()
    for target, context in pairs:
        assert torch.equal(context, initial[~torch.isin(initial, target)])
    images = torch.tensor([1., 4.]).view(2, 1, 1, 1)
    full = torch.arange(196).float().view(1, -1, 1).expand(2, -1, -1)

    def encoder(x, indices):
        return x.flatten(1)[:, None] + indices[:, :, None]

    def predictor(context, enc, pred):
        return context[:, :1] + pred[0][:, :, None] * 0.5

    expected = torch.zeros(2, 196)
    for indices, visible in pairs:
        first_visible = visible[0]
        expected[:, indices] += (images.flatten()[:, None] + first_visible - indices * 0.5).abs()
    expected /= coverage.clamp_min(1)
    for chunk in (1, 2, 7):
        cfg.evaluation.jepa.masks_per_batch = chunk
        model = JEPAInference(cfg, images.device)
        result = model.score(images, full, encoder, predictor)
        torch.testing.assert_close(result.flatten(1), expected)
        for i in range(2):
            single = model.score(images[i:i+1], full[i:i+1], encoder, predictor)
            torch.testing.assert_close(result[i], single[0])


@pytest.mark.parametrize("mode,width", [("all", 0), ("all", 1), ("bottom_right", 1), ("bottom_right", 2)])
def test_border_before_restoration(mode: str, width: int) -> None:
    post = load_config().evaluation.postprocessing
    raw = torch.arange(1, 26, dtype=torch.float32).reshape(5, 5)
    original = raw.clone()
    expected = raw.clone()
    if width:
        expected[5-width:, :] = 0
        expected[:, 5-width:] = 0
        if mode == "all":
            expected[:width, :] = 0
            expected[:, :width] = 0
    roi = np.ones((21, 28), dtype=bool)
    box = (2, 1, 26, 19)
    baseline = restore_map(expected, box, roi, post, 32)
    corrected = post.model_copy(update={"zero_border_patches": width, "border_mode": mode})
    np.testing.assert_array_equal(restore_map(raw, box, roi, corrected, 32), baseline)
    torch.testing.assert_close(raw, original)


def test_border_config() -> None:
    data = load_config().model_dump()
    post = data["evaluation"]["postprocessing"]
    del post["border_mode"], post["zero_border_patches"]
    assert Config.model_validate(data).evaluation.postprocessing.zero_border_patches == 0
    for mode, width in [("all", -1), ("all", 7), ("bottom_right", 14), ("left", 1)]:
        post.update(border_mode=mode, zero_border_patches=width)
        with pytest.raises(ValidationError):
            Config.model_validate(data)


def test_cpu_border_ablation(tmp_path: Path) -> None:
    """A normal slice has a border peak larger than the central tumor score."""
    config = load_config()
    config.evaluation.postprocessing.gaussian_sigma = 0
    (tmp_path / "evaluation_config.yaml").write_text(yaml.safe_dump(config.model_dump()))
    (tmp_path / "normalization.json").write_text("{}")
    folder = tmp_path / "anomaly_maps"
    folder.mkdir()
    records = []
    for label in (0, 1):
        image = np.zeros((14, 14), dtype=np.float32)
        mask = image.astype(bool)
        grid = image.copy()
        if label:
            mask[6, 6] = True
            grid[6, 6] = 1
        else:
            grid[-1, -1] = 10
        records.append(dict(name=str(label), label=label, file=f"{label}.npz", box=[0, 0, 14, 14]))
        np.savez(folder / f"{label}.npz", mask=mask, roi=np.ones_like(mask), original=image,
                 **{"grid_JEPA": grid, "grid_K-Means": grid * 2})
    (tmp_path / "scores_manifest.json").write_text(json.dumps(records))
    rows, fig = compare_borders(tmp_path, 1, "bottom_right")
    assert [row["image_auroc"] for row in rows] == [0, 1, 0, 1]
    assert [row["pixel_ap"] for row in rows] == [.5, 1, .5, 1]
    assert fig.axes[2].images[0].get_array().max() > 0
    assert fig.axes[3].images[0].get_array().max() == 0


def test_restore() -> None:
    post = load_config().evaluation.postprocessing
    post.gaussian_sigma = 0
    original = np.zeros((8, 10), dtype=np.uint8)
    original[1:5, 3:7] = 100
    original[2, 5] = 0
    roi = foreground(original, True)
    scores = torch.tensor([[1., 2.], [3., 4.]])
    output = restore_map(scores, (3, 1, 7, 5), roi, post, model_size=8)
    assert output.shape == original.shape and not output[~roi].any()
    assert output[1, 3] == 1 and output[4, 6] == 4
    assert output[2, 4] == pytest.approx(1.75)
    double = restore_map(scores, (3, 1, 7, 5), roi, post, model_size=3)
    assert double[2, 4] == pytest.approx(1.9375)
    assert foreground(original, False).all()


def test_scaling() -> None:
    limits = {"min": 2.0, "max": 10.0}
    np.testing.assert_allclose(normalize(np.array([4., 6.]), limits), [0.25, 0.5])
    assert not normalize(np.ones(2), {"min": 1., "max": 1.}).any()


def test_global_test_scaling(tmp_path: Path) -> None:
    """Extrema span batches but never methods or saved healthy distributions."""
    raw = [
        {"K-Means": np.array([[2., 4.]]), "JEPA": np.array([[130., 140.]])},
        {"K-Means": np.array([[6., 10.]]), "JEPA": np.array([[100., 120.]])},
    ]
    mask = np.zeros((1, 2), dtype=bool)
    test = [
        SimpleNamespace(name=str(i), label=i, original=mask, mask=mask, box=(0, 0, 2, 1),
                        roi=~mask, maps=maps, grids={})
        for i, maps in enumerate(raw)
    ]
    for split in ("train", "validation"):
        for method in raw[0]:
            np.save(tmp_path / f"{split}_{method}.npy", [-1000., 1000.])
    # Each batch already contains its synthetic model output.
    run = SimpleNamespace(settings=SimpleNamespace(batch_size=1), maps=lambda batch: batch,
                          methods=("K-Means", "JEPA"))
    _save_scores(run, test, tmp_path)
    saved = SavedScores(tmp_path)
    assert saved.limits == {"K-Means": {"min": 2, "max": 10}, "JEPA": {"min": 100, "max": 140}}
    for i, item in enumerate(saved):
        for method in raw[i]:
            np.testing.assert_array_equal(item.maps[method], raw[i][method])
    first = saved[0]
    np.testing.assert_allclose(normalize(first.maps["K-Means"], saved.limits["K-Means"]), [[0., .25]])
    np.testing.assert_allclose(normalize(first.maps["JEPA"], saved.limits["JEPA"]), [[.75, 1.]])
    np.testing.assert_array_equal(first.maps["JEPA"], raw[0]["JEPA"])


def test_patch_statistics() -> None:
    """Ignore uncovered JEPA positions and split a tied maximum fairly."""
    coverage = np.array([[0, 2], [1, 4]])
    grids = [
        {"JEPA": np.array([[0., 4.], [4., 1.]]), "K-Means": np.array([[8., 1.], [0., 1.]])},
        {"JEPA": np.array([[0., 2.], [6., 1.]]), "K-Means": np.array([[4., 1.], [2., 3.]])},
    ]
    stats = patch_summary(grids, coverage)
    np.testing.assert_allclose(stats["JEPA_mean"], [[np.nan, 3], [5, 1]])
    np.testing.assert_allclose(stats["JEPA_std"], [[np.nan, 1], [1, 0]])
    np.testing.assert_allclose(stats["JEPA_argmax_frequency"], [[np.nan, .25], [.75, 0]])
    np.testing.assert_allclose(stats["K-Means_argmax_frequency"], [[1, 0], [0, 0]])
    assert stats["K-Means_mean"][0, 0] == 6
    with pytest.raises(ValueError, match="Incomplete"):
        patch_summary([grids[0], {}], coverage)


def test_metrics() -> None:
    truth = np.array([False, True, False, True])
    scores = np.array([0., 0.6, 0.5, 0.9])
    metrics, _ = ranking(truth, scores, truth, scores)
    assert all(v == 1 for v in metrics.values())
    scores[2] = 0.7
    metrics, _ = ranking(truth, scores, truth, scores)
    assert metrics["pixel_auroc"] == 0.75
    assert metrics["pixel_ap"] == pytest.approx(5 / 6)
    assert metrics["image_auroc"] == 0.75
    assert metrics["image_ap"] == pytest.approx(5 / 6)
    assert set(metrics) == {"pixel_auroc", "image_auroc", "pixel_ap", "image_ap"}


def test_random_slices(tmp_path: Path) -> None:
    """Old scores work without grids, a config, calibration or reading unselected files."""
    folder = tmp_path / "anomaly_maps"
    folder.mkdir()
    records = [{"name": str(i), "file": f"{i}.npz", "label": 0} for i in range(3)]
    (tmp_path / "scores_manifest.json").write_text(json.dumps(records))
    limits = {name: {"min": 0, "max": 8} for name in ("K-Means", "JEPA")}
    (tmp_path / "normalization.json").write_text(json.dumps(limits))
    image = np.full((2, 2), 4, dtype=np.float32)
    np.savez(folder / "1.npz", original=image, mask=image == 0, roi=image > 0,
             **{"K-Means": image, "JEPA": image / 2})
    assert SavedScores(tmp_path)[1].grids == {}
    fig = random_slices(tmp_path, n=1, seed=0)
    assert len(fig.axes) == 4 and fig.axes[0].get_xlabel() == "1"
    for ax, expected in zip(fig.axes[2:], [0.5, 0.25]):
        np.testing.assert_allclose(ax.images[0].get_array(), expected)
        assert ax.images[0].get_clim() == (0, 1)


def test_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Use a real tiny encoder and predictor, with no training or network."""
    data = load_config().model_dump()
    data["data"].update(dataset="medianomaly", crop_size=64)
    data["mask"].update(patch_size=8, num_pred_masks=2)
    data["predictor"].update(embed_dim=32, num_heads=4)
    data["training"].update(num_workers=0, validation_ratio=0.25)
    data["evaluation"].update(batch_size=2, num_visualizations=2)
    data["evaluation"]["kmeans"].update(n_clusters=3, batch_size=64, max_iter=3)
    data["evaluation"]["jepa"].update(num_masks=6)
    cfg = Config.model_validate(data)
    snapshot = cfg.model_dump(exclude={"evaluation"})
    del snapshot["data"]["dataset"]
    assert Config.model_validate(snapshot).evaluation.batch_size == 8

    for folder in ("train", "test/normal", "test/tumor", "test/annotation"):
        (tmp_path / folder).mkdir(parents=True)
    rng = np.random.default_rng(42)
    for i in range(6):
        group = "train" if i < 4 else ("test/normal" if i == 4 else "test/tumor")
        array = rng.integers(10, 200, (33 + i, 50), dtype=np.uint8)
        array[:4] = 0
        Image.fromarray(array).save(tmp_path / group / f"patient_{i}_flair.png")
    mask = np.zeros_like(array)
    mask[10:20, 15:25] = 255
    annotation = tmp_path / "test/annotation/patient_5_seg.png"
    Image.fromarray(mask).save(annotation)
    test = read_test(cfg, tmp_path)
    assert not test[0].mask.any() and test[1].mask.sum() == 100
    with pytest.raises(ValueError, match="overlap"):
        read_test(cfg, tmp_path, [Path("patient_5_other.png")])

    model = DINOv3ViTModel(DINOv3ViTConfig(
        image_size=64, patch_size=8, hidden_size=24, intermediate_size=48,
        num_register_tokens=4, num_hidden_layers=1, num_attention_heads=3,
    ))
    monkeypatch.setattr("src.training.train.AutoModel.from_pretrained", lambda name: model)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    encoder, predictor = build_models(cfg)
    predictor.eval()
    images = torch.stack([test[0].image, test[1].image])
    full = encoder(images)
    jepa = JEPAInference(cfg, images.device)
    batched = jepa.score(images, full, encoder, predictor)
    single = torch.cat([
        jepa.score(images[i:i+1], full[i:i+1], encoder, predictor) for i in range(2)
    ])
    torch.testing.assert_close(batched, single)
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    torch.save({
        "config": snapshot, "backbone": cfg.encoder.model_name,
        "split_digest": _split_digest(*build_dataloaders(cfg, tmp_path)),
        "predictor": predictor.state_dict(),
    }, tmp_path / "best_checkpoint.pt")

    # A failed run can still reuse the fitted centroids.
    annotation.unlink()
    with pytest.raises(FileNotFoundError):
        evaluate(tmp_path, tmp_path)
    output = tmp_path / "evaluation"
    Image.fromarray(mask).save(annotation)
    Image.new("L", (45, 28), 255).save(test.paths[0])
    def refuse_refit(*args):
        pytest.fail("A valid centroid cache should be reused")
    monkeypatch.setattr(KMeansAnomalyDetector, "fit", refuse_refit)
    results = evaluate(tmp_path, tmp_path)
    assert set(results) == {"JEPA", "K-Means"}
    assert not (output / "thresholds.json").exists()
    assert not list(output.glob("validation_*.npy")) and not list(output.glob("train_*.npy"))
    assert {p.stem for p in (output / "figures").glob("*.png")} == {
        "roc", "precision_recall", "score_distributions", "mask_coverage", "qualitative_comparison",
        "patch_statistics",
    }
    assert len(list(output.glob("*.csv"))) == 2
    saved = SavedScores(output)
    assert len(saved) == 2
    with np.load(output / "patch_statistics.npz") as stats:
        assert len(stats.files) == 6
        for method in saved.limits:
            assert np.nansum(stats[f"{method}_argmax_frequency"]) == pytest.approx(1)
            assert stats[f"{method}_mean"].shape == (cfg.grid_size, cfg.grid_size)
    for name in saved.limits:
        maps = [normalize(item.maps[name], saved.limits[name]) for item in saved]
        assert min(m.min() for m in maps) == pytest.approx(0)
        assert max(m.max() for m in maps) == pytest.approx(1)
        assert set(results[name]) == {
            "pixel_auroc", "image_auroc", "pixel_ap", "image_ap",
            "fit_seconds", "seconds_per_image", "images_per_second", "peak_gpu_mib",
        }
        for item, record in zip(saved, saved.records):
            grid = item.grids[name]
            assert grid.shape == (cfg.grid_size, cfg.grid_size)
            restored = restore_map(torch.from_numpy(grid), tuple(record["box"]), item.roi,
                                   cfg.evaluation.postprocessing, cfg.data.crop_size)
            np.testing.assert_array_equal(restored, item.maps[name])
    np.testing.assert_allclose(saved[1].grids["JEPA"], batched[1].detach().numpy(), atol=1e-5)
    cached = load_patch_statistics(output)
    (output / "patch_statistics.npz").unlink()
    for key, values in load_patch_statistics(output).items():
        np.testing.assert_equal(values, cached[key])
    before = (output / "metrics.json").read_bytes()
    original_files = {p: p.read_bytes() for p in (output / "anomaly_maps").glob("*.npz")}
    rows, fig = compare_borders(output, 1, "bottom_right", n=2)
    assert len(rows) == 4 and len(fig.axes) == 12
    for row in rows:
        if row["variant"] == "Before":
            for key in ("pixel_auroc", "image_auroc", "pixel_ap", "image_ap"):
                assert row[key] == pytest.approx(results[row["method"]][key])
    assert all(path.read_bytes() == content for path, content in original_files.items())
    with pytest.raises(FileExistsError):
        evaluate_saved(output, output)
    with pytest.raises(FileExistsError):
        evaluate(tmp_path, tmp_path)
    # Replay an old evaluation with no patch grids and unused threshold files.
    for path in (output / "anomaly_maps").glob("*.npz"):
        with np.load(path) as arrays:
            old = {k: arrays[k] for k in arrays.files if not k.startswith("grid_")}
        np.savez_compressed(path, **old)
    (output / "thresholds.json").write_text("{}")
    assert load_patch_statistics(output) == {}
    with pytest.raises(ValueError, match="Missing raw patch grids"):
        compare_borders(output)
    assert evaluate_saved(output, tmp_path / "replay") == results
    assert not (tmp_path / "replay" / "patch_statistics.npz").exists()
    assert before == (output / "metrics.json").read_bytes()
    Image.new("L", (40, 40), 100).save(tmp_path / "train/patient_9_flair.png")
    with pytest.raises(ValueError, match="split differs"):
        evaluate(tmp_path, tmp_path, output_dir=tmp_path / "other")


def test_image_only_metrics() -> None:
    """Without masks, pixel metrics are absent instead of meaningless."""
    metrics, curves = ranking(None, None, np.array([0, 1, 0, 1]), np.array([0., .6, .7, .9]))
    assert metrics["pixel_auroc"] is None and metrics["pixel_ap"] is None
    assert metrics["image_auroc"] == 0.75 and curves == {}


def test_lag_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """LAG has image labels only: image metrics, no pixel metric or pixel figure."""
    data = load_config().model_dump()
    data["data"].update(dataset="lag", crop_size=64)
    data["mask"].update(patch_size=8, num_pred_masks=2)
    data["predictor"].update(embed_dim=32, num_heads=4)
    data["training"].update(num_workers=0, validation_ratio=0.25)
    data["evaluation"].update(batch_size=2, num_visualizations=2)
    data["evaluation"]["kmeans"].update(n_clusters=3, batch_size=64, max_iter=3)
    data["evaluation"]["jepa"].update(num_masks=6)
    cfg = Config.model_validate(data)

    root = tmp_path / "LAG"
    (root / "images").mkdir(parents=True)
    rng = np.random.default_rng(0)
    names = {"train": [f"{i:04d}.jpg" for i in range(4)], "0": ["0010.jpg", "0011.jpg"],
             "1": ["0012.jpg", "0013.jpg"]}
    for name in sum(names.values(), []):
        array = rng.integers(10, 200, (50, 50, 3), dtype=np.uint8)
        array[:3] = 0
        Image.fromarray(array).save(root / "images" / name)
    lists = {"train": {"0": names["train"]}, "test": {"0": names["0"], "1": names["1"]}}
    (root / "data.json").write_text(json.dumps(lists), encoding="utf-8")

    model = DINOv3ViTModel(DINOv3ViTConfig(
        image_size=64, patch_size=8, hidden_size=24, intermediate_size=48,
        num_register_tokens=4, num_hidden_layers=1, num_attention_heads=3,
    ))
    monkeypatch.setattr("src.training.train.AutoModel.from_pretrained", lambda name: model)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    _, predictor = build_models(cfg)
    experiment = tmp_path / "experiment"
    experiment.mkdir()
    (experiment / "config.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.warns(UserWarning, match="patient separation"):
        digest = _split_digest(*build_dataloaders(cfg, root))
    torch.save({"config": cfg.model_dump(), "backbone": cfg.encoder.model_name,
                "split_digest": digest, "predictor": predictor.state_dict()},
               experiment / "best_checkpoint.pt")

    with pytest.warns(UserWarning, match="patient separation"):
        results = evaluate(experiment, root)
    output = experiment / "evaluation"
    assert set(results) == {"JEPA", "K-Means"}
    for metrics in results.values():
        assert metrics["pixel_auroc"] is None and metrics["pixel_ap"] is None
        assert 0 <= metrics["image_auroc"] <= 1
    assert {p.stem for p in (output / "figures").glob("*.png")} == {
        "mask_coverage", "qualitative_comparison", "patch_statistics",
    }
    assert [r["label"] for r in SavedScores(output).records] == [0, 0, 1, 1]
    assert evaluate_saved(output, tmp_path / "replay") == results

    # The paper scores RSNA images with the map mean: replay on CPU without inference.
    mean = evaluate_saved(output, tmp_path / "mean", image_score="mean")
    assert json.loads((tmp_path / "mean" / "image_score.json").read_text()) == {"image_score": "mean"}
    saved = SavedScores(output)
    rows = (tmp_path / "mean" / "per_image_metrics.csv").read_text().splitlines()[1:]
    first = float(rows[0].split(",")[-1])
    name = rows[0].split(",")[2]
    assert first == pytest.approx(float(saved[0].maps[name][saved[0].roi].mean()))
    assert all(m["pixel_auroc"] is None for m in mean.values())

