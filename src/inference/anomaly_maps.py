import numpy as np
from scipy.ndimage import gaussian_filter
from torch import Tensor
from torch.nn.functional import interpolate

from src.config import Postprocessing


def foreground(original: np.ndarray, exclude_background: bool) -> np.ndarray:
    """Use raw intensity only to exclude exact black background pixels."""
    if not exclude_background:
        return np.ones(original.shape[:2], dtype=bool)
    return original[:, :, :3].any(axis=2) if original.ndim == 3 else original != 0


def restore_map(
    scores: Tensor, box: tuple[int, int, int, int], roi: np.ndarray, config: Postprocessing,
    model_size: int,
) -> np.ndarray:
    """Optionally clear patch borders, then resize, restore the crop and smooth."""
    left, top, right, bottom = box
    width = config.zero_border_patches
    if width:
        config.check_border(min(scores.shape))
        # Keep the aggregated scores intact for future CPU comparisons.
        scores = scores.clone()
        scores[-width:, :] = 0
        scores[:, -width:] = 0
        if config.border_mode == "all":
            scores[:width, :] = 0
            scores[:, :width] = 0
    grid = scores[None, None]
    grid = interpolate(grid, size=(model_size, model_size), mode=config.interpolation, align_corners=False)
    crop = interpolate(
        grid, size=(bottom - top, right - left),
        mode=config.interpolation, align_corners=False,
    )
    result = np.zeros(roi.shape, dtype=np.float32)
    result[top:bottom, left:right] = crop[0, 0].cpu().numpy()
    if config.gaussian_sigma:
        result = gaussian_filter(result, config.gaussian_sigma)
    result[~roi] = 0
    return result
