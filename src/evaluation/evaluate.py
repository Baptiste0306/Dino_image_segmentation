import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.baselines.kmeans import KMeansAnomalyDetector
from src.config import Config, Distillation, Evaluation, load_config
from src.data.dataset import BraTSDataset
from src.data.transforms import make_transforms
from src.evaluation.scores import COMBINED, METHODS, PHASE2, SavedScores, SavedSlice, normalize
from src.evaluation.data import EvaluationDataset, Slice, test_dataset, training_paths
from src.evaluation.metrics import patch_summary, ranking
from src.evaluation.visualization import (
    coverage_figure, distribution, patch_figure, plot_results, random_slices,
)
from src.inference.anomaly_maps import foreground, restore_map
from src.inference.jepa import JEPAInference
from src.models.student import distillation_score
from src.training.distill import build_student
from src.training.train import NOT_PHASE1, build_models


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
        if saved.model_dump(exclude=NOT_PHASE1) != config.model_dump(exclude=NOT_PHASE1):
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
        self.methods = METHODS
        self.student = None
        student = experiment_dir / "student" / "best_student.pt"
        if student.exists():
            self._load_student(student)

    def _load_student(self, path: Path) -> None:
        """Add the phase 2 methods when a student was trained in this experiment."""
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["split_digest"] != self.digest or state["backbone"] != self.config.encoder.model_name:
            raise ValueError("The student was trained on another split or teacher")
        settings = Distillation.model_validate(state["distillation"])
        self.student = build_student(self.config, self.encoder.output_dim, settings)
        self.student.load_state_dict(state["student"])
        self.student.eval()
        self.student_seconds = sum(row["seconds"] for row in state["history"])
        self.weight = self.config.distillation.weight
        self.methods = METHODS + PHASE2

    def calibrate(self, folder: Path) -> None:
        """Put JEPA and distillation on one scale with normal validation slices only.

        Each map becomes (score - median) / (99th percentile - median), so neither test
        images nor anomalies influence the combination.
        """
        loader = DataLoader(self.validation, batch_size=self.settings.batch_size, collate_fn=list)
        pixels = {"JEPA": [], "Distillation": []}
        for batch in tqdm(loader, desc="Calibration (normal validation)"):
            for result in self.maps(batch, tuple(pixels)):
                for name, values in pixels.items():
                    # One pixel in 16 is plenty for two quantiles and keeps memory low.
                    values.append(result.maps[name][result.roi][::16])
        self.calibration = {}
        for name, values in pixels.items():
            median, high = np.percentile(np.concatenate(values), [50, 99])
            self.calibration[name] = {"median": float(median), "p99": float(high)}
        _json(folder / "calibration.json", {"weight": self.weight, **self.calibration})

    def combine(self, maps: dict[str, np.ndarray], roi: np.ndarray) -> np.ndarray:
        """(1 - weight) x calibrated JEPA + weight x calibrated distillation."""
        scaled = {}
        for name, values in self.calibration.items():
            spread = max(values["p99"] - values["median"], 1e-8)
            scaled[name] = (maps[name] - values["median"]) / spread
        result = (1 - self.weight) * scaled["JEPA"] + self.weight * scaled["Distillation"]
        result[~roi] = 0
        return result.astype(np.float32)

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
    def maps(self, batch: list[Slice], methods: tuple[str, ...] | None = None) -> list[SavedSlice]:
        """Run the full encoder once, whatever the number of methods requested."""
        methods = methods or self.methods
        needed = set(methods) | ({"JEPA", "Distillation"} if COMBINED in methods else set())
        images = torch.stack([item.image for item in batch]).to(self.device)
        full = self.encoder(images)
        grids = {}
        if "K-Means" in needed:
            grids["K-Means"] = self.kmeans.score(full).cpu()
        if "JEPA" in needed:
            grids["JEPA"] = self.jepa.score(images, full, self.encoder, self.predictor).cpu()
        if "Distillation" in needed:
            side = self.config.grid_size
            grids["Distillation"] = distillation_score(self.student, images, full, side).cpu()
        post = self.settings.postprocessing
        size = self.config.data.crop_size
        results = []
        for i, item in enumerate(batch):
            roi = foreground(item.original, post.exclude_background)
            if not roi.any():
                raise ValueError(f"Empty foreground in {item.name}")
            maps = {key: restore_map(grid[i], item.box, roi, post, size) for key, grid in grids.items()}
            if COMBINED in methods:
                maps[COMBINED] = self.combine(maps, roi)
            maps = {key: maps[key] for key in methods}
            if not all(np.isfinite(value).all() for value in maps.values()):
                raise FloatingPointError(f"Non-finite score in {item.name}")
            # Keep the original patch scores before any resizing or smoothing.
            patches = {key: grid[i].numpy() for key, grid in grids.items() if key in methods}
            results.append(SavedSlice(item.name, item.label, item.original, item.mask, roi, maps, patches))
        return results

    def benchmark(self) -> dict[str, dict]:
        """Time each standalone method including transfer, backbone and restoration."""
        loader = DataLoader(self.validation, batch_size=self.settings.batch_size, collate_fn=list)
        batch = next(iter(loader))
        results = {}
        for name in self.methods:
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


def _save_scores(run: Comparison, test: EvaluationDataset, folder: Path) -> None:
    """Save raw maps and accumulate independent extrema over all test batches."""
    maps_dir = folder / "anomaly_maps"
    maps_dir.mkdir(exist_ok=True)
    records = []
    limits = {name: {"min": float("inf"), "max": float("-inf")} for name in run.methods}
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


def evaluate_saved(
    source: str | Path, output_dir: str | Path, image_score: str | None = None
) -> dict:
    """Rebuild the comparison on CPU in a separate directory, with no inference.

    image_score ("max" or "mean") replaces the saved choice, e.g. to replay with the mean.
    """
    source, folder = Path(source), Path(output_dir)
    folder.mkdir(parents=True, exist_ok=False)
    return _report(source, folder, image_score)


def _report(source: Path, folder: Path, image_score: str | None = None) -> dict:
    """Pool ROI pixels and reduce each map to one image score, with test-wide scaling."""
    saved = SavedScores(source)
    settings = load_config(source / "evaluation_config.yaml").evaluation
    if image_score is not None:
        settings.image_score = image_score
    reduce = np.max if settings.image_score == "max" else np.mean
    _json(folder / "image_score.json", {"image_score": settings.image_score})
    timing = json.loads((source / "timing.json").read_text(encoding="utf-8"))
    figures = folder / "figures"
    figures.mkdir(exist_ok=True)
    coverage = np.load(source / "coverage.npy")
    coverage_figure(coverage).savefig(figures / "mask_coverage.png", dpi=300)

    labels = np.array([record["label"] for record in saved.records])
    # Methods saved with this evaluation: K-Means and JEPA, plus phase 2 if a student existed.
    methods = list(saved.limits)
    truth, rows, grids = [], [], []
    for item in tqdm(saved, desc="Read test masks"):
        grids.append(item.grids)
        truth.append(item.mask[item.roi])

    actual = np.concatenate(truth)
    del truth
    # Image-level datasets (LAG) have no annotated pixel: skip pixel metrics and plots.
    pixel_level = bool(actual.any())
    results, curves, histograms = {}, {}, {}
    # One method at a time: all test pixels of every method do not fit in Colab's RAM.
    for name in methods:
        arrays = [saved.roi_scores(i, name) for i in tqdm(range(len(saved)), desc=name)]
        image_scores = np.array([reduce(a) for a in arrays])
        rows += [{"slice": record["name"], "label": record["label"], "method": name,
                  "image_score": float(score)} for record, score in zip(saved.records, image_scores)]
        values = np.concatenate(arrays) if pixel_level else None
        del arrays
        image_scores = normalize(image_scores, saved.limits[name])
        if pixel_level:
            values = normalize(values, saved.limits[name])
            metrics, curves[name] = ranking(actual, values, labels, image_scores)
            histograms[name] = distribution(actual, values)
        else:
            metrics, curves[name] = ranking(None, None, labels, image_scores)
        results[name] = {**metrics, **timing[name]}
        del values

    _csv(folder / "per_image_metrics.csv", rows)
    _json(folder / "metrics.json", results)
    _csv(folder / "benchmark.csv", [{"method": key, **metrics} for key, metrics in results.items()])
    if pixel_level:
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
    if (folder / "metrics.json").exists():
        raise FileExistsError("Use a new output directory or evaluate_saved() for a CPU replay")
    if (folder / "scores_manifest.json").exists():
        # Inference finished but the report was interrupted: finish it without the models.
        print("Saved test scores found: building the report only")
        return _report(folder, folder)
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
    if run.student is not None:
        run.calibrate(folder)
    timing = run.benchmark()
    timing["K-Means"]["fit_seconds"] = fit_seconds
    timing["JEPA"]["fit_seconds"] = None
    for name in set(run.methods) & set(PHASE2):
        timing[name]["fit_seconds"] = run.student_seconds
    _json(folder / "timing.json", timing)

    test = test_dataset(run.config, data_dir, run.train_paths + run.val_paths)
    _save_scores(run, test, folder)
    return _report(folder, folder)
