import hashlib
import json
from pathlib import Path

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
from src.evaluation.data import test_dataset as read_test
from src.evaluation.scores import SavedScores, normalize
from src.evaluation.explore import Explorer, counts
from src.evaluation.evaluate import Comparison, complete_calibration, evaluate, evaluate_saved
from src.evaluation.metrics import calibrate, ranking, segmentation
from src.inference.anomaly_maps import foreground, restore_map
from src.inference.jepa import JEPAInference, make_masks
from src.training.train import _split_digest, build_models


def test_evaluation_config() -> None:
    data = load_config().model_dump()
    snapshot = load_config().model_dump()
    snapshot["evaluation"] = {"save_anomaly_maps": False}
    assert Config.model_validate(snapshot).evaluation == load_config().evaluation
    data["evaluation"]["calibration"]["threshold_quantile"] = 1.1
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


def test_metrics() -> None:
    truth = np.array([False, True, False, True])
    scores = np.array([0., 0.6, 0.5, 0.9])
    metrics, _ = ranking(truth, scores, truth, scores)
    assert all(v == 1 for v in metrics.values())
    scores[2] = 0.7
    metrics, _ = ranking(truth, scores, truth, scores)
    assert metrics["pixel_auroc"] == 0.75
    assert metrics["pixel_ap"] == pytest.approx(5 / 6)
    assert metrics["oracle_test_dice"] == pytest.approx(0.8)
    assert segmentation(truth, scores > 0.6)["dice"] == 0.5
    assert segmentation(~truth | truth, truth)["recall"] == 0.5
    empty = np.zeros(2, dtype=bool)
    assert segmentation(empty, empty)["dice"] == 1
    assert calibrate(np.arange(101), load_config().evaluation.calibration)[0.99] == 99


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

    # A missing annotation must stop testing but cannot prevent calibration.
    annotation.unlink()
    with pytest.raises(FileNotFoundError):
        evaluate(tmp_path, tmp_path)
    output = tmp_path / "evaluation"
    cutoffs = json.loads((output / "thresholds.json").read_text())
    Image.fromarray(mask).save(annotation)
    Image.new("L", (45, 28), 255).save(test.paths[0])
    def refuse_refit(*args):
        pytest.fail("A valid centroid cache should be reused")
    monkeypatch.setattr(KMeansAnomalyDetector, "fit", refuse_refit)
    results = evaluate(tmp_path, tmp_path)
    assert json.loads((output / "thresholds.json").read_text()) == cutoffs
    assert set(results) == {"JEPA", "K-Means"}
    for method in results:
        assert results[method]["threshold"] == cutoffs[method]["0.99"]
    assert len(list((output / "figures").glob("*.png"))) == 7
    assert len(list((output / "anomaly_maps").glob("*.npz"))) == 2
    assert len(list(output.glob("*.csv"))) == 3
    saved = SavedScores(output)
    explorer = Explorer(saved)
    for name in saved.limits:
        maps = [normalize(item.maps[name], saved.limits[name]) for item in saved]
        assert min(m.min() for m in maps) == pytest.approx(0)
        assert max(m.max() for m in maps) == pytest.approx(1)
        maps = [item.maps[name] for item in saved]
        pixels, images_cm = explorer.matrices(name, np.array([0.5, np.inf]), 10)
        actual = np.concatenate([item.mask.flatten() for item in saved])
        detected = np.concatenate([m.flatten() > 0.5 for m in maps])
        assert counts(pixels[0])["Dice"] == segmentation(actual, detected)["dice"]
        assert images_cm[0, :, 1].tolist() == [int((m > 0.5).sum() >= 10) for m in maps]
        assert images_cm[1, :, 1].sum() == 0
    before = (output / "metrics.json").read_bytes()
    with pytest.raises(FileExistsError):
        evaluate_saved(output, output)
    assert evaluate_saved(output, tmp_path / "replay") == results
    assert before == (output / "metrics.json").read_bytes()
    # Simulate an existing run missing just the healthy JEPA training distribution.
    path = output / "train_JEPA.npy"
    expected = np.load(path)
    path.unlink()
    original = Comparison.maps
    calls = []

    def tracked(run, batch, methods):
        calls.append(methods)
        assert all(item.name in {p.name for p in run.train_paths} for item in batch)
        return original(run, batch, methods)

    monkeypatch.setattr(Comparison, "maps", tracked)
    complete_calibration(output, tmp_path, tmp_path)
    assert calls and set(calls) == {("JEPA",)}
    np.testing.assert_array_equal(np.load(path), expected)
    complete_calibration(output, tmp_path / "absent", tmp_path / "absent")
    assert before == (output / "metrics.json").read_bytes()
    assert json.loads((output / "thresholds.json").read_text()) == cutoffs
    Image.new("L", (40, 40), 100).save(tmp_path / "train/patient_9_flair.png")
    with pytest.raises(ValueError, match="split differs"):
        evaluate(tmp_path, tmp_path, output_dir=tmp_path / "other")
