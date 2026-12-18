"""Read-only CPU comparison of patch border suppression on the same test slices."""

from contextlib import ExitStack
from pathlib import Path
from random import Random
from tempfile import TemporaryFile

import numpy as np
import torch
from matplotlib.figure import Figure
from tqdm.auto import tqdm

from src.config import BorderMode, Postprocessing, load_config
from src.evaluation.metrics import ranking
from src.evaluation.scores import METHODS, SavedScores, normalize
from src.inference.anomaly_maps import restore_map


def compare_borders(
    output_dir: str | Path, zero_border_patches: int = 1, border_mode: BorderMode = "all",
    n: int = 3, seed: int | None = 42,
) -> tuple[list[dict], Figure]:
    """Rebuild both conditions from original grids, without loading model weights."""
    saved = SavedScores(output_dir)
    config = load_config(saved.folder / "evaluation_config.yaml")
    post = config.evaluation.postprocessing.model_dump()
    post.update(zero_border_patches=zero_border_patches, border_mode=border_mode)
    after = Postprocessing.model_validate(post)
    after.check_border(config.grid_size)
    before = after.model_copy(update={"zero_border_patches": 0})
    variants = {"Before": before, "After": after}
    if n < 1 or not len(saved):
        raise ValueError("Select at least one test slice")
    selected = set(Random(seed).sample(range(len(saved)), min(n, len(saved))))
    examples = []
    labels = np.array([record["label"] for record in saved.records])
    keys = [(method, variant) for method in METHODS for variant in variants]
    maxima = {key: [] for key in keys}
    rows, limits = [], {}

    # Read each Drive archive once. Keep the four pixel vectors on local scratch disk.
    with ExitStack() as stack:
        files = {key: stack.enter_context(TemporaryFile()) for key in keys}
        truth_file = stack.enter_context(TemporaryFile())
        for i, record in enumerate(tqdm(saved.records, desc="Restore test grids on CPU")):
            with np.load(saved.folder / "anomaly_maps" / record["file"]) as data:
                if not all(f"grid_{name}" in data.files for name in METHODS):
                    raise ValueError("Missing raw patch grids. Border comparison requires a grid export.")
                roi, mask = data["roi"], data["mask"]
                mask[roi].tofile(truth_file)
                maps = {}
                for method in METHODS:
                    grid = torch.from_numpy(data[f"grid_{method}"])
                    for variant, settings in variants.items():
                        key = (method, variant)
                        image = restore_map(grid, tuple(record["box"]), roi, settings, config.data.crop_size)
                        pixels = image[roi]
                        pixels.tofile(files[key])
                        maxima[key].append(pixels.max())
                        if i in selected:
                            maps[key] = image
                if i in selected:
                    examples.append((record["name"], data["original"], mask, maps))

        truth = np.memmap(truth_file, dtype=bool, mode="r")
        for method, variant in tqdm(keys, desc="Rank test scores"):
            key = (method, variant)
            raw = np.memmap(files[key], dtype=np.float32, mode="r")
            bounds = {"min": float(raw.min()), "max": float(raw.max())}
            limits[key] = bounds
            metrics, _ = ranking(truth, normalize(raw, bounds), labels,
                                 normalize(np.asarray(maxima[key]), bounds))
            rows.append({"method": method, "variant": variant, **metrics})
            del raw
        del truth

    return rows, _comparison_figure(rows, examples, limits, after)


def _comparison_figure(rows: list[dict], examples: list[tuple], limits: dict, after: Postprocessing) -> Figure:
    """Print paired metrics and use one display range per method across both variants."""
    print(f"After: {after.zero_border_patches} patch(es), mode={after.border_mode}")
    print("Method    Variant    Pixel AUROC  Image AUROC     Pixel AP     Image AP")
    for row in rows:
        print(f"{row['method']:<10}{row['variant']:<9}", end="")
        print("".join(f"{row[k]:13.5f}" for k in ("pixel_auroc", "image_auroc", "pixel_ap", "image_ap")))

    scales = {}
    for method in METHODS:
        before_bounds, after_bounds = limits[method, "Before"], limits[method, "After"]
        scales[method] = {"min": min(before_bounds["min"], after_bounds["min"]),
                          "max": max(before_bounds["max"], after_bounds["max"])}
    fig = Figure(figsize=(15, 2.7 * len(examples) + 0.6), layout="constrained")
    axes = fig.subplots(len(examples), 6, squeeze=False)
    for row, (name, original, mask, maps) in zip(axes, examples):
        row[0].imshow(original, cmap="gray")
        row[0].set_xlabel(name, fontsize=8)
        row[1].imshow(mask, cmap="gray", vmin=0, vmax=1)
        for ax, key in zip(row[2:], limits):
            ax.imshow(normalize(maps[key], scales[key[0]]), cmap="inferno", vmin=0, vmax=1)
        for ax in row:
            ax.set(xticks=[], yticks=[])
    titles = ["MRI", "Ground truth", *(f"{m} | {v}" for m, v in limits)]
    for ax, title in zip(axes[0], titles):
        ax.set_title(title, fontsize=11)
    fig.supxlabel(f"Border width: {after.zero_border_patches} | Mode: {after.border_mode} | Shared scale per method")
    return fig
