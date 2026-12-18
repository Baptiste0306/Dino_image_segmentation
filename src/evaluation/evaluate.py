import csv
import hashlib
import json
from collections.abc import Iterator
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryFile
from time import perf_counter

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.baselines.kmeans import KMeansAnomalyDetector
from src.config import Config, Evaluation, load_config
from src.data.dataset import BraTSDataset
from src.data.transforms import make_transforms
from src.evaluation.calibration import SPLITS, missing_references, reference_scores
from src.evaluation.scores import SavedScores, normalize
from src.evaluation.data import EvaluationDataset, Slice, test_dataset, training_paths
from src.evaluation.metrics import calibrate, ranking, segmentation
from src.evaluation.visualization import (
    METHODS, comparison, coverage_figure, distribution, plot_results, select_examples,
)
from src.inference.anomaly_maps import foreground, restore_map
from src.inference.jepa import JEPAInference
from src.training.train import build_models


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


class Comparison:
    """Share one backbone, one verified split and fixed masks across methods."""

    def __init__(
        self, experiment_dir: Path, data_dir: Path, checkpoint: str, settings: Evaluation | None = None
    ) -> None:
        config = load_config(experiment_dir / "config.yaml")
        if settings is not None:
            config.evaluation = settings
        state = torch.load(experiment_dir / checkpoint, map_location="cpu", weights_only=True)
        saved = Config.model_validate(state["config"])
        if saved.model_dump(exclude={"evaluation"}) != config.model_dump(exclude={"evaluation"}):
            raise ValueError("Experiment and checkpoint training settings differ")
        if state["backbone"] != config.encoder.model_name:
            raise ValueError("Backbone reference differs from checkpoint")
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

    def fit_baseline(self, folder: Path, *, reuse_only: bool = False) -> float:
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
            keys = {key}
            if reuse_only and self.config.data.dataset == "medianomaly":
                # Snapshots from before BMAD had no dataset field.
                signature["data"].pop("dataset")
                keys.add(hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest())
            if info["key"] in keys:
                centers = np.load(cache, allow_pickle=False)
                if centers.shape != (cfg.n_clusters, self.encoder.output_dim) or not np.isfinite(centers).all():
                    raise ValueError("Invalid cached K-Means centers")
                self.kmeans = KMeansAnomalyDetector(torch.from_numpy(centers).to(self.device))
                return info["fit_seconds"]

        if reuse_only:
            raise ValueError("Calibration requires matching original K-Means centroids and metadata")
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
    def maps(self, batch: list[Slice], methods: tuple[str, ...] = METHODS) -> list[tuple[np.ndarray, dict[str, np.ndarray]]]:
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
            results.append((roi, maps))
        return results

    def batches(self, dataset: EvaluationDataset, desc: str, methods: tuple[str, ...] = METHODS) -> Iterator[tuple[Slice, np.ndarray, dict[str, np.ndarray]]]:
        """Keep original geometries separate when image sizes differ."""
        loader = DataLoader(dataset, batch_size=self.settings.batch_size, collate_fn=list)
        for batch in tqdm(loader, desc=desc):
            for item, (roi, maps) in zip(batch, self.maps(batch, methods)):
                yield item, roi, maps

    def save_references(self, folder: Path, missing: dict[str, tuple[str, ...]]) -> None:
        """Stream healthy pixels through local temporary files, one pass per split."""
        for split, methods in missing.items():
            dataset = self.validation if split == "validation" else EvaluationDataset(self.config, self.train_paths)
            with ExitStack() as stack:
                files = {name: stack.enter_context(TemporaryFile()) for name in methods}
                for _, roi, maps in self.batches(dataset, f"Healthy {split}", methods):
                    for name, file in files.items():
                        maps[name][roi].astype(np.float32, copy=False).tofile(file)
                for name, file in files.items():
                    path = folder / f"{split}_{name}.npy"
                    temporary = path.with_suffix(".partial.npy")
                    values = np.memmap(file, dtype=np.float32, mode="r")
                    np.save(temporary, values)
                    del values
                    temporary.replace(path)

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


def complete_calibration(output_dir: str | Path, experiment_dir: str | Path, data_dir: str | Path) -> None:
    """Append missing healthy references to an existing run. Never open test images."""
    folder = Path(output_dir)
    missing = missing_references(folder)
    if not missing:
        return
    saved = load_config(folder / "evaluation_config.yaml")
    metadata = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    run = Comparison(Path(experiment_dir), Path(data_dir), metadata["checkpoint"], saved.evaluation)
    if run.digest != metadata["split_digest"] or run.config != saved:
        raise ValueError("Calibration requires the original experiment and split")
    if any("K-Means" in methods for methods in missing.values()):
        run.fit_baseline(folder, reuse_only=True)
    run.save_references(folder, missing)


def preview(
    experiment_dir: str | Path, data_dir: str | Path, count: int = 2, settings: Evaluation | None = None
) -> dict:
    """Smoke-test JEPA on normal validation images without fitting the baseline."""
    run = Comparison(Path(experiment_dir), Path(data_dir), "best_checkpoint.pt", settings)
    items = [run.validation[i] for i in range(min(count, len(run.validation)))]
    return {item.name: maps["JEPA"].shape for item, (_, maps) in zip(items, run.maps(items, ("JEPA",)))}


def _save_scores(run: Comparison, dataset: EvaluationDataset, folder: Path) -> None:
    """Persist raw scores and ground truth before threshold-independent CPU analysis."""
    maps_dir = folder / "anomaly_maps"
    maps_dir.mkdir(exist_ok=True)
    records = []
    limits = {name: {"min": float("inf"), "max": float("-inf")} for name in METHODS}
    for i, (item, roi, maps) in enumerate(run.batches(dataset, "Test")):
        filename = f"{i:06d}.npz"
        np.savez_compressed(maps_dir / filename, original=item.original, mask=item.mask, roi=roi, **maps)
        records.append({
            "name": item.name, "file": filename, "label": item.label,
            "height": roi.shape[0], "width": roi.shape[1], "box": item.box,
        })
        for name, values in maps.items():
            bounds = limits[name]
            bounds["min"] = min(bounds["min"], float(values[roi].min()))
            bounds["max"] = max(bounds["max"], float(values[roi].max()))
    _json(folder / "normalization.json", limits)
    _json(folder / "scores_manifest.json", records)


def evaluate_saved(source: str | Path, output_dir: str | Path) -> dict:
    """Rebuild the comparison on CPU in a separate directory, with no inference."""
    source, folder = Path(source), Path(output_dir)
    folder.mkdir(parents=True, exist_ok=False)
    return _report(source, folder)


def _report(source: Path, folder: Path) -> dict:
    """Use saved raw cutoffs for decisions and global test scaling for ranking."""
    saved = SavedScores(source)
    config = load_config(source / "evaluation_config.yaml")
    settings = config.evaluation
    timing = json.loads((source / "timing.json").read_text(encoding="utf-8"))
    # Replay the original decisions even after adding new healthy distributions.
    original = json.loads((source / "thresholds.json").read_text(encoding="utf-8"))
    thresholds = {name: {float(q): t for q, t in row.items()} for name, row in original.items()}
    if source != folder:
        _json(folder / "thresholds.json", thresholds)
    figures = folder / "figures"
    figures.mkdir(exist_ok=True)
    coverage_figure(np.load(source / "coverage.npy")).savefig(figures / "mask_coverage.png", dpi=300)
    quantile = settings.calibration.threshold_quantile
    cutoffs = {name: thresholds[name][quantile] for name in METHODS}
    labels = [record["label"] for record in saved.records]
    selected = select_examples(labels, settings.num_visualizations, settings.jepa.seed)
    examples, extremes = {}, {}
    scores = {name: [] for name in METHODS}
    truth, rows = [], []
    for i, item in enumerate(saved):
        roi, maps = item.roi, item.maps
        actual = item.mask[roi]
        truth.append(actual)
        if i in selected:
            examples[i] = (item, maps)
        for name in METHODS:
            values = maps[name][roi]
            scores[name].append(values)
            stats = segmentation(actual, values > np.float64(cutoffs[name]))
            rows.append({"slice": item.name, "label": item.label, "method": name,
                         "image_score": float(values.max()), **stats})
            # Keep only the best/worst tumor and largest FP/FN examples in memory.
            ranks = {}
            if item.label:
                ranks.update({"Best Dice": stats["dice"], "Worst Dice": -stats["dice"]})
                if stats["fn"]:
                    ranks["False negatives"] = stats["fn"]
            elif stats["fp"]:
                ranks["False positives"] = stats["fp"]
            for category, rank in ranks.items():
                key = f"{name}\n{category}"
                if key not in extremes or rank > extremes[key][0]:
                    extremes[key] = (rank, (item, maps))
    _csv(folder / "per_image_metrics.csv", rows)

    actual = np.concatenate(truth)
    del truth
    results, curves, histograms = {}, {}, {}
    sensitivity = []
    for name in METHODS:
        arrays = scores.pop(name)
        maxima = np.array([a.max() for a in arrays])
        values = np.concatenate(arrays)
        del arrays
        # Healthy thresholds stay on the original raw scale.
        metrics = {}
        for q, threshold in thresholds[name].items():
            stats = segmentation(actual, values > np.float64(threshold))
            sensitivity.append({"method": name, "quantile": q, "threshold": threshold, **stats})
            if q == quantile:
                metrics.update({"threshold": threshold, **stats})
        values = normalize(values, saved.limits[name])
        maxima = normalize(maxima, saved.limits[name])
        continuous, curves[name] = ranking(actual, values, np.asarray(labels), maxima)
        histograms[name] = distribution(actual, values)
        results[name] = {**continuous, **metrics, **timing[name]}
        del values

    _json(folder / "metrics.json", results)
    _csv(folder / "benchmark.csv", [{"method": key, **metrics} for key, metrics in results.items()])
    _csv(folder / "sensitivity_analysis.csv", sensitivity)
    plot_results(figures, curves, histograms, sensitivity)
    random_rows = [
        (f"Random #{i + 1}\n" + ("Tumor" if labels[i] else "Normal"), examples[i])
        for i in selected
    ]
    comparison(random_rows, cutoffs, figures / "qualitative_comparison.png")
    comparison([(k, v[1]) for k, v in extremes.items()], cutoffs, figures / "extremes_and_errors.png")
    return results


def evaluate(
    experiment_dir: str | Path, data_dir: str | Path,
    checkpoint: str = "best_checkpoint.pt", output_dir: str | Path | None = None,
    settings: Evaluation | None = None,
) -> dict:
    """Fit on train, calibrate on healthy pixels, then compare both methods on test."""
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
    run.save_references(folder, {split: METHODS for split in SPLITS})
    calibration = run.settings.calibration
    thresholds = {
        name: calibrate(reference_scores(folder, name, calibration.source), calibration, inplace=True)
        for name in METHODS
    }
    _json(folder / "thresholds.json", thresholds)

    # Even the test directory is opened only after the thresholds are saved.
    test = test_dataset(run.config, data_dir, run.train_paths + run.val_paths)
    _save_scores(run, test, folder)
    return _report(folder, folder)
