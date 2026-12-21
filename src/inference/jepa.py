from collections import defaultdict
from contextlib import nullcontext
from math import sqrt
from random import Random

import numpy as np
import torch
from torch import Tensor

from src.config import Config, Range
from src.models.dinov3_encoder import DINOv3Encoder
from src.models.predictor import JEPAPredictor


def _size(side: int, scale: Range, ratio: Range, seed: int) -> tuple[int, int]:
    """MADJEPA uses the same Torch draw for area and aspect ratio."""
    draw = torch.rand(1, generator=torch.Generator().manual_seed(seed)).item()
    area = int(side**2 * (scale[0] + draw * (scale[1] - scale[0])))
    aspect = ratio[0] + draw * (ratio[1] - ratio[0])
    h = min(round(sqrt(area * aspect)), side - 1)
    w = min(round(sqrt(area / aspect)), side - 1)
    if min(h, w) == 0:
        raise ValueError("Block too small for this grid")
    return h, w


def _context(grid: Tensor, target: Tensor, config: Config) -> Tensor:
    """Restart NumPy RandomState at attempt 1 for every target."""
    mask, side = config.mask, config.grid_size
    for attempt in range(1, mask.max_attempts + 1):
        h, w = _size(side, mask.enc_mask_scale, mask.enc_mask_aspect_ratio, attempt)
        rng = np.random.RandomState(attempt)
        top, left = rng.randint(side - h), rng.randint(side - w)
        region = grid[top:top+h, left:left+w].flatten()
        visible = region[~torch.isin(region, target)]
        if len(visible) >= mask.enc_min_keep and len(visible):
            return visible
    raise ValueError("No valid inference context for this target")


def make_masks(config: Config) -> list[tuple[Tensor, Tensor]]:
    """Return (target, context) pairs without modifying global random streams."""
    side, cfg, mask = config.grid_size, config.evaluation.jepa, config.mask
    grid = torch.arange(side**2).view(side, side)
    pairs = []
    for seed in range(cfg.seed, cfg.seed + cfg.num_masks):
        h, w = _size(side, mask.pred_mask_scale, mask.pred_mask_aspect_ratio, seed)
        rng = Random(seed)
        top = rng.sample(range(side - h + 1), 1)[0]
        left = rng.sample(range(side - w + 1), 1)[0]
        target = grid[top:top+h, left:left+w].flatten()
        pairs.append((target, _context(grid, target, config)))
    return pairs


class JEPAInference:
    """Batch rectangles only when both token counts match, without padding."""

    def __init__(self, config: Config, device: torch.device) -> None:
        self.side = config.grid_size
        chunk = config.evaluation.jepa.masks_per_batch
        groups = defaultdict(list)
        pairs = make_masks(config)
        for target, context in pairs:
            groups[len(target), len(context)].append((target, context))
        self.batches = []
        for group in groups.values():
            for i in range(0, len(group), chunk):
                targets, contexts = zip(*group[i:i+chunk])
                self.batches.append((torch.stack(targets).to(device), torch.stack(contexts).to(device)))
        flat = torch.cat([target for target, _ in pairs])
        self.coverage = torch.bincount(flat, minlength=self.side**2).to(device)
        self.streams: list[torch.cuda.Stream] = []

    @torch.inference_mode()
    def score(
        self, images: Tensor, full: Tensor, encoder: DINOv3Encoder, predictor: JEPAPredictor
    ) -> Tensor:
        """Average L2 errors over all rectangles containing each patch."""
        return self.score_heads(images, full, encoder, [predictor])[0]

    @torch.inference_mode()
    def score_heads(
        self, images: Tensor, full: Tensor, encoder: DINOv3Encoder,
        predictors: list[JEPAPredictor],
    ) -> Tensor:
        """Share each masked encoding, returning grids in [head, image, row, column] order."""
        batch = len(images)
        sums = full.new_zeros(len(predictors), batch, self.side**2)
        main = None
        if images.is_cuda and len(predictors) > 1:
            main = torch.cuda.current_stream(images.device)
            while len(self.streams) < len(predictors):
                self.streams.append(torch.cuda.Stream(device=images.device))
        for target, visible_indices in self.batches:
            # Flatten [rectangles, images] in mask-first order for both branches.
            context = visible_indices.repeat_interleave(batch, dim=0)
            indices = target.repeat_interleave(batch, dim=0)
            visible = encoder(images.repeat(len(target), 1, 1, 1), context)
            expected = full[:, target]
            patches = target.flatten().expand(batch, -1)
            for i, predictor in enumerate(predictors):
                if main is not None:
                    self.streams[i].wait_stream(main)
                with torch.cuda.stream(self.streams[i]) if main is not None else nullcontext():
                    prediction = predictor(visible, [context], [indices])
                    prediction = prediction.view(len(target), batch, target.size(1), -1).transpose(0, 1)
                    errors = torch.linalg.vector_norm(prediction - expected, dim=-1)
                    sums[i].scatter_add_(1, patches, errors.flatten(1))
            # Join before the main stream can reuse the shared input buffers.
            if main is not None:
                for stream in self.streams[:len(predictors)]:
                    main.wait_stream(stream)
        return (sums / self.coverage.clamp_min(1)).view(len(predictors), batch, self.side, self.side)
