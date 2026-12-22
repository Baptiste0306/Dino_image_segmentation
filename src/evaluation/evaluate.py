import csv
import hashlib
import json
from pathlib import Path
from shutil import copyfile, disk_usage
from tempfile import TemporaryDirectory, TemporaryFile
from time import perf_counter
from typing import BinaryIO

import numpy as np
import torch
import yaml
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.baselines.kmeans import KMeansAnomalyDetector
from src.config import Config, Evaluation, load_config
from src.data.dataset import BraTSDataset
from src.data.transforms import make_transforms
from src.evaluation.scores import METHODS, SavedScores, SavedSlice, normalize
from src.evaluation.data import EvaluationDataset, Slice, test_dataset, training_paths
from src.evaluation.metrics import patch_summary, ranking
from src.evaluation.visualization import (
    coverage_figure, distribution, patch_figure, plot_results, random_slices,
)
from src.inference.anomaly_maps import foreground, restore_map
from src.inference.jepa import JEPAInference
from src.models.predictor import JEPAPredictor
from src.training.train import build_encoder, build_models


def _csv(path: Path, rows: list[dict]) -> None:
    """Save a table with a stable header."""
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _json(path: Path, values: dict) -> None:
    path.write_text(json.dumps(values, indent=2, allow_nan=False), encoding="utf-8")


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _load_predictor(checkpoint: Path, *, mmap: bool = False) -> tuple[Config, dict]:
    """Validate metadata before sharing an encoder or loading predictor weights."""
    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=mmap)
    state = {key: state[key] for key in ("config", "backbone", "split_digest", "predictor")}
    saved = Config.model_validate(state["config"])
    path = checkpoint.parent / "config.yaml"
    config = load_config(path) if path.is_file() else saved
    if saved.model_dump(exclude={"evaluation"}) != config.model_dump(exclude={"evaluation"}):
        raise ValueError("Experiment and checkpoint training settings differ")
    if state["backbone"] != config.encoder.model_name:
        raise ValueError("Backbone reference differs from checkpoint")
    return config, state


class Comparison:
    """Share one backbone, one verified split and fixed masks across methods."""

    def __init__(
        self, experiment_dir: Path, data_dir: Path, checkpoint: str, settings: Evaluation | None = None
    ) -> None:
        config, state = _load_predictor(experiment_dir / checkpoint)
        if settings is not None:
            config.evaluation = settings
        self.config = config
        self.settings = config.evaluation
        self.digest = state["split_digest"]
        self.train_paths, self.val_paths = training_paths(config, data_dir, self.digest)
        self.validation = EvaluationDataset(config, self.val_paths)
        self.encoder, self.predictor = build_models(config)
        self.predictor.load_state_dict(state["predictor"])
        self.predictor.eval()
        self.encoder.eval()
        self.device = next(self.encoder.parameters()).device
        self.jepa = JEPAInference(config, self.device)

    def fit_baseline(self, folder: Path) -> float:
        """Reuse only centroids from the same split, backbone, transforms and fit settings."""
        cfg = self.settings.kmeans
        signature = {
            "split": self.digest, "model": self.config.encoder.model_name,
            "revision": getattr(self.encoder.backbone.config, "_commit_hash", None),
            "data": self.config.data.model_dump(), "kmeans": cfg.model_dump(),
        }
        key = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
        cache = folder / "kmeans_centroids.npy"
        metadata = folder / "kmeans_cache.json"
        if cache.exists() and metadata.exists():
            info = json.loads(metadata.read_text(encoding="utf-8"))
            if info["key"] == key:
                centers = np.load(cache, allow_pickle=False)
                if centers.shape != (cfg.n_clusters, self.encoder.output_dim) or not np.isfinite(centers).all():
                    raise ValueError("Invalid cached K-Means centers")
                self.kmeans = KMeansAnomalyDetector(torch.from_numpy(centers).to(self.device))
                return info["fit_seconds"]

        transform = make_transforms(train=False, **self.config.data.transform_kwargs())
        loader = DataLoader(BraTSDataset(self.train_paths, transform), batch_size=self.settings.batch_size)
        _sync(self.device)
        start = perf_counter()
        self.kmeans = KMeansAnomalyDetector.fit(self.encoder, loader, self.config.grid_size, cfg)
        _sync(self.device)
        seconds = perf_counter() - start
        # A partial write must never be treated as a reusable fit.
        metadata.unlink(missing_ok=True)
        np.save(cache, self.kmeans.centroids.cpu().numpy())
        _json(metadata, {"key": key, "fit_seconds": seconds})
        return seconds

    @torch.inference_mode()
    def maps(self, batch: list[Slice], methods: tuple[str, ...] = METHODS) -> list[SavedSlice]:
        """Run the full encoder once, including when both methods are requested."""
        images = torch.stack([item.image for item in batch]).to(self.device)
        full = self.encoder(images)
        grids = {}
        if "K-Means" in methods:
            grids["K-Means"] = self.kmeans.score(full).cpu()
        if "JEPA" in methods:
            grids["JEPA"] = self.jepa.score(images, full, self.encoder, self.predictor).cpu()
        post = self.settings.postprocessing
        size = self.config.data.crop_size
        results = []
        for i, item in enumerate(batch):
            roi = foreground(item.original, post.exclude_background)
            if not roi.any():
                raise ValueError(f"Empty foreground in {item.name}")
            maps = {key: restore_map(grid[i], item.box, roi, post, size) for key, grid in grids.items()}
            if not all(np.isfinite(value).all() for value in maps.values()):
                raise FloatingPointError(f"Non-finite score in {item.name}")
            # Keep the original patch scores before any resizing or smoothing.
            patches = {key: grid[i].numpy() for key, grid in grids.items()}
            results.append(SavedSlice(item.name, item.label, item.original, item.mask, roi, maps, patches))
        return results

    def benchmark(self) -> dict[str, dict]:
        """Time each standalone method including transfer, backbone and restoration."""
        loader = DataLoader(self.validation, batch_size=self.settings.batch_size, collate_fn=list)
        batch = next(iter(loader))
        results = {}
        for name in METHODS:
            self.maps(batch, (name,))
            _sync(self.device)
            if self.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(self.device)
            start = perf_counter()
            repeats = 3
            for _ in range(repeats):
                self.maps(batch, (name,))
            _sync(self.device)
            duration = (perf_counter() - start) / (len(batch) * repeats)
            results[name] = {
                "seconds_per_image": duration, "images_per_second": 1 / duration,
                "peak_gpu_mib": torch.cuda.max_memory_allocated(self.device) / 2**20
                if self.device.type == "cuda" else None,
            }
        return results


def evaluate_jepa(
    checkpoint: Path, data_dir: Path, settings: Evaluation,
    *, expected_experiment: str | None = None,
) -> dict[str, float]:
    """Score only JEPA on the official test slices without fitting K-Means."""
    run = Comparison(checkpoint.parent, data_dir, checkpoint.name, settings)
    cfg = run.config
    if expected_experiment is not None and (
        cfg.data.dataset != "bmad" or cfg.predictor.depth != 2
        or cfg.training.intensity.experiment != expected_experiment
    ):
        raise ValueError(f"Expected BMAD, depth 2 and {expected_experiment} in {checkpoint}")
    test = test_dataset(cfg, data_dir, run.train_paths + run.val_paths)
    loader = DataLoader(test, batch_size=settings.batch_size, collate_fn=list)
    masks, scores, labels, maxima = [], [], [], []
    for batch in tqdm(loader, desc="JEPA test"):
        for item in run.maps(batch, methods=("JEPA",)):
            values = item.maps["JEPA"][item.roi]
            masks.append(item.mask[item.roi])
            scores.append(values)
            labels.append(item.label)
            maxima.append(values.max())

    return _aurocs(np.concatenate(masks), np.concatenate(scores), labels, maxima)


def _aurocs(
    truth: np.ndarray, values: np.ndarray, labels: list[int], maxima: list[float],
) -> dict[str, float]:
    if not truth.any() or truth.all() or len(set(labels)) != 2:
        raise ValueError("AUROC requires both classes at pixel and image level")
    limits = {"min": float(values.min()), "max": float(values.max())}
    return {
        "pixel_auroc": float(roc_auc_score(truth, normalize(values, limits))),
        "image_auroc": float(roc_auc_score(labels, normalize(np.asarray(maxima), limits))),
    }


def _shared_settings(config: Config) -> dict:
    """Compare only settings used by test preprocessing, inference masks and the model."""
    return {
        "encoder": config.encoder.model_dump(),
        "data": config.data.model_dump(exclude={"crop_scale"}),
        "mask": config.mask.model_dump(exclude={
            "include_last_position", "num_enc_masks", "num_pred_masks", "allow_overlap",
        }),
        "predictor": config.predictor.model_dump(exclude={"init_std", "dropout"}),
    }


def evaluate_intensity_heads(
    checkpoints: dict[str, Path], data_dir: Path, settings: Evaluation,
) -> dict[str, dict[str, float]]:
    """Stage predictor weights on local disk before building the single resident model."""
    with TemporaryDirectory() as temp:
        scratch = Path(temp)
        weights = {}
        metadata = {}
        for i, (name, path) in enumerate(checkpoints.items()):
            print(f"Preparing {name}", flush=True)
            folder = scratch / str(i)
            folder.mkdir()
            local = folder / "checkpoint.pt"
            copyfile(path, local)
            config_path = path.parent / "config.yaml"
            if config_path.is_file():
                copyfile(config_path, folder / "config.yaml")
            # Map the original checkpoint locally so AdamW tensors never need to be read.
            config, state = _load_predictor(local, mmap=True)
            if config.training.intensity.experiment != name:
                raise ValueError(f"{path}: training.intensity.experiment="
                                 f"{config.training.intensity.experiment!r}, expected {name!r}")
            metadata[name] = (config, state["split_digest"])
            weights[name] = folder / "weights.pt"
            torch.save(state["predictor"], weights[name])
            del state
            local.unlink()
        return _evaluate_heads(weights, metadata, data_dir, settings, scratch)


def _evaluate_heads(
    weights: dict[str, Path], metadata: dict[str, tuple[Config, str]],
    data_dir: Path, settings: Evaluation, scratch: Path,
) -> dict[str, dict[str, float]]:
    cfg, split = metadata["baseline"]
    cfg.evaluation = settings
    if cfg.data.dataset != "bmad" or cfg.predictor.depth != 2:
        raise ValueError("Expected an unaugmented two-layer BMAD reference")
    reference = _shared_settings(cfg)
    for name, (other, digest) in metadata.items():
        differences = []
        if digest != split:
            differences.append("split_digest differs from baseline (training/validation files or order)")
        for section, fields in _shared_settings(other).items():
            for key, value in fields.items():
                expected = reference[section][key]
                if value != expected:
                    differences.append(f"{section}.{key}={value!r}, baseline={expected!r}")
        if differences:
            raise ValueError(f"Incompatible {name} checkpoint\n" + "\n".join(differences))

    train_paths, val_paths = training_paths(cfg, data_dir, split)
    test = test_dataset(cfg, data_dir, train_paths + val_paths)
    encoder = build_encoder(cfg)
    device = next(encoder.parameters()).device
    width = encoder.output_dim
    jepa = JEPAInference(cfg, device)
    loader = DataLoader(test, batch_size=settings.batch_size, collate_fn=list)
    pixels = 0
    for path in test.paths:
        with Image.open(path) as image:
            pixels += image.width * image.height
    # FP32 embeddings, two boolean masks and one head's FP32 score per pixel.
    required = len(test) * jepa.tokens_per_image * width * 4 + pixels * 6 + len(loader) * 65536
    free = disk_usage(scratch).free
    print(f"Local cache + scores: ~{required / 2**30:.2f} GiB, free: {free / 2**30:.2f} GiB")
    if required > free:
        raise OSError("Insufficient local disk space for the BMAD embedding cache")

    start = perf_counter()
    files = []
    for i, batch in enumerate(tqdm(loader, desc="1/2 | DINOv3 extraction")):
        images = torch.stack([item.image for item in batch]).to(device)
        geometry = []
        for item in batch:
            roi = foreground(item.original, settings.postprocessing.exclude_background)
            if not roi.any():
                raise ValueError(f"Empty foreground in {item.name}")
            geometry.append((item.box, item.label, torch.from_numpy(roi), torch.from_numpy(item.mask)))
        path = scratch / f"batch_{i}.pt"
        torch.save((jepa.extract(images, encoder), geometry), path)
        files.append(path)
    del encoder
    print(f"DINOv3 + cache: {perf_counter() - start:.1f} s", flush=True)

    predictor = JEPAPredictor(width, cfg.grid_size, **cfg.predictor.model_dump()).to(device).eval()
    results = {}
    for name, path in weights.items():
        start = perf_counter()
        predictor.load_state_dict(torch.load(path, map_location="cpu", weights_only=True, mmap=True))
        labels, maxima = [], []
        with TemporaryFile(dir=scratch) as positive, TemporaryFile(dir=scratch) as negative:
            for file in tqdm(files, desc=f"2/2 | {name}"):
                packed, geometry = torch.load(file, map_location="cpu", weights_only=True, mmap=True)
                grids = jepa.score_cached(packed.to(device), len(geometry), predictor).cpu()
                del packed
                for grid, (box, label, region, mask) in zip(grids, geometry, strict=True):
                    roi = region.numpy()
                    truth = mask.numpy()[roi]
                    pixels = restore_map(grid, box, roi, settings.postprocessing, cfg.data.crop_size)[roi]
                    if not np.isfinite(pixels).all():
                        raise FloatingPointError(f"Invalid scores for {name} in {file.name}")
                    pixels[truth].tofile(positive)
                    pixels[~truth].tofile(negative)
                    labels.append(label)
                    maxima.append(pixels.max())
            if len(set(labels)) != 2:
                raise ValueError("Image AUROC requires both classes")
            print(f"{name} inference + maps: {perf_counter() - start:.1f} s", flush=True)
            start = perf_counter()
            results[name] = _disk_aurocs(positive, negative, labels, maxima)
            print(f"{name} AUROC: {perf_counter() - start:.1f} s | {results[name]}", flush=True)
    return results


def _disk_aurocs(
    positive: BinaryIO, negative: BinaryIO, labels: list[int], maxima: list[float],
) -> dict[str, float]:
    """Count positive-negative wins and half ties exactly, scanning negatives in chunks."""
    if not positive.tell() or not negative.tell():
        raise ValueError("Pixel AUROC requires both classes")
    pos = np.memmap(positive, dtype=np.float32, mode="r+")
    neg = np.memmap(negative, dtype=np.float32, mode="r")
    limits = {"min": float(min(pos.min(), neg.min())), "max": float(max(maxima))}
    chunk = 1_000_000
    for start in range(0, len(pos), chunk):
        part = pos[start:start + chunk]
        part[:] = normalize(part, limits)
    pos.sort()
    wins = 0
    for start in range(0, len(neg), chunk):
        values = normalize(neg[start:start + chunk], limits)
        values.sort()
        # Positive scores greater than a negative win twice, equal ones win once.
        wins += 2 * len(values) * len(pos)
        wins -= int(pos.searchsorted(values, side="left").sum())
        wins -= int(pos.searchsorted(values, side="right").sum())
    return {
        "pixel_auroc": wins / (2 * len(pos) * len(neg)),
        "image_auroc": float(roc_auc_score(labels, normalize(np.asarray(maxima), limits))),
    }


def _save_scores(run: Comparison, test: EvaluationDataset, folder: Path) -> None:
    """Save raw maps and accumulate independent extrema over all test batches."""
    maps_dir = folder / "anomaly_maps"
    maps_dir.mkdir(exist_ok=True)
    records = []
    limits = {name: {"min": float("inf"), "max": float("-inf")} for name in METHODS}
    loader = DataLoader(test, batch_size=run.settings.batch_size, collate_fn=list)
    for batch in tqdm(loader, desc="Test"):
        for item, result in zip(batch, run.maps(batch)):
            filename = f"{len(records):06d}.npz"
            grids = {f"grid_{name}": grid for name, grid in result.grids.items()}
            np.savez_compressed(
                maps_dir / filename, original=item.original, mask=item.mask,
                roi=result.roi, **result.maps, **grids,
            )
            records.append({
                "name": item.name, "file": filename, "label": item.label,
                "height": item.mask.shape[0], "width": item.mask.shape[1], "box": item.box,
            })
            for name, values in result.maps.items():
                bounds = limits[name]
                pixels = values[result.roi]
                bounds["min"] = min(bounds["min"], float(pixels.min()))
                bounds["max"] = max(bounds["max"], float(pixels.max()))
    _json(folder / "normalization.json", limits)
    _json(folder / "scores_manifest.json", records)


def evaluate_saved(source: str | Path, output_dir: str | Path) -> dict:
    """Rebuild the comparison on CPU in a separate directory, with no inference."""
    source, folder = Path(source), Path(output_dir)
    folder.mkdir(parents=True, exist_ok=False)
    return _report(source, folder)


def _report(source: Path, folder: Path) -> dict:
    """Pool ROI pixels and use one maximum per slice, with test-wide scaling."""
    saved = SavedScores(source)
    settings = load_config(source / "evaluation_config.yaml").evaluation
    timing = json.loads((source / "timing.json").read_text(encoding="utf-8"))
    figures = folder / "figures"
    figures.mkdir(exist_ok=True)
    coverage = np.load(source / "coverage.npy")
    coverage_figure(coverage).savefig(figures / "mask_coverage.png", dpi=300)

    labels = np.array([record["label"] for record in saved.records])
    scores = {name: [] for name in METHODS}
    truth, rows, grids = [], [], []
    for item in tqdm(saved, desc="Read test scores"):
        grids.append(item.grids)
        truth.append(item.mask[item.roi])
        for name in METHODS:
            values = item.maps[name][item.roi]
            scores[name].append(values)
            rows.append({"slice": item.name, "label": item.label, "method": name,
                         "image_score": float(values.max())})
    _csv(folder / "per_image_metrics.csv", rows)

    actual = np.concatenate(truth)
    del truth
    results, curves, histograms = {}, {}, {}
    for name in METHODS:
        arrays = scores.pop(name)
        maxima = np.array([a.max() for a in arrays])
        values = np.concatenate(arrays)
        del arrays
        values = normalize(values, saved.limits[name])
        maxima = normalize(maxima, saved.limits[name])
        metrics, curves[name] = ranking(actual, values, labels, maxima)
        histograms[name] = distribution(actual, values)
        results[name] = {**metrics, **timing[name]}
        del values

    _json(folder / "metrics.json", results)
    _csv(folder / "benchmark.csv", [{"method": key, **metrics} for key, metrics in results.items()])
    plot_results(figures, curves, histograms)
    stats = patch_summary(grids, coverage)
    if stats:
        np.savez(folder / "patch_statistics.npz", **stats)
        patch_figure(stats).savefig(figures / "patch_statistics.png", dpi=300)
    examples = random_slices(source, n=settings.num_visualizations, seed=settings.jepa.seed)
    examples.savefig(figures / "qualitative_comparison.png", dpi=300)
    return results


def evaluate(
    experiment_dir: str | Path, data_dir: str | Path,
    checkpoint: str = "best_checkpoint.pt", output_dir: str | Path | None = None,
    settings: Evaluation | None = None,
) -> dict:
    """Fit K-Means on train and compare continuous scores on test."""
    experiment = Path(experiment_dir)
    folder = Path(output_dir) if output_dir else experiment / "evaluation"
    if (folder / "scores_manifest.json").exists() or (folder / "metrics.json").exists():
        raise FileExistsError("Use a new output directory or evaluate_saved() for a CPU replay")
    figures = folder / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    run = Comparison(experiment, Path(data_dir), checkpoint, settings)
    _json(folder / "run.json", {"checkpoint": checkpoint, "split_digest": run.digest})
    (folder / "evaluation_config.yaml").write_text(
        yaml.safe_dump(run.config.model_dump(), sort_keys=False), encoding="utf-8"
    )
    counts = run.jepa.coverage.view(run.config.grid_size, -1).cpu().numpy()
    np.save(folder / "coverage.npy", counts)
    fit_seconds = run.fit_baseline(folder)
    timing = run.benchmark()
    timing["K-Means"]["fit_seconds"] = fit_seconds
    timing["JEPA"]["fit_seconds"] = None
    _json(folder / "timing.json", timing)

    test = test_dataset(run.config, data_dir, run.train_paths + run.val_paths)
    _save_scores(run, test, folder)
    return _report(folder, folder)
