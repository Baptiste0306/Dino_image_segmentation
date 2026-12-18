from itertools import product
from random import Random

import torch
from torch import Tensor

from src.config import JEPASettings
from src.models.dinov3_encoder import DINOv3Encoder
from src.models.predictor import JEPAPredictor


def make_masks(side: int, config: JEPASettings) -> Tensor:
    """Tile the full grid first, then sample distinct extra rectangles."""
    h, w = config.mask_height, config.mask_width
    if max(h, w) > side or h * w == side**2:
        raise ValueError("A target must fit the grid and leave a visible context")
    rows = sorted({min(i, side - h) for i in range(0, side, h)})
    cols = sorted({min(i, side - w) for i in range(0, side, w)})
    origins = list(product(rows, cols))
    possible = set(product(range(side - h + 1), range(side - w + 1)))
    if not len(origins) <= config.num_masks <= len(possible):
        raise ValueError(f"num_masks must be between {len(origins)} and {len(possible)}")
    remaining = sorted(possible.difference(origins))
    origins += Random(config.seed).sample(remaining, config.num_masks - len(origins))
    grid = torch.arange(side**2).view(side, side)
    return torch.stack([grid[i:i+h, j:j+w].flatten() for i, j in origins])


class JEPAInference:
    """Reuse the same target and context indices for validation and test."""

    def __init__(self, side: int, config: JEPASettings, device: torch.device) -> None:
        self.side = side
        self.chunk = config.masks_per_batch
        self.targets = make_masks(side, config).to(device)
        count = len(self.targets)
        grid = torch.arange(side**2, device=device).expand(count, -1)
        visible = torch.ones_like(grid, dtype=torch.bool).scatter_(1, self.targets, False)
        self.contexts = grid[visible].view(count, -1)
        self.coverage = torch.bincount(self.targets.flatten(), minlength=side**2)
        if (self.coverage == 0).any():
            raise ValueError("Every patch must be predicted at least once")

    @torch.inference_mode()
    def score(
        self, images: Tensor, full: Tensor, encoder: DINOv3Encoder, predictor: JEPAPredictor
    ) -> Tensor:
        """Average L2 errors over all rectangles containing each patch."""
        batch = len(images)
        sums = full.new_zeros(batch, self.side**2)
        for start in range(0, len(self.targets), self.chunk):
            # Flatten [rectangles, images] in mask-first order for both branches.
            target = self.targets[start:start + self.chunk]
            context = self.contexts[start:start + self.chunk].repeat_interleave(batch, dim=0)
            indices = target.repeat_interleave(batch, dim=0)
            visible = encoder(images.repeat(len(target), 1, 1, 1), context)
            prediction = predictor(visible, [context], [indices])
            # full[:, target] has shape [B, rectangles, M, D].
            prediction = prediction.view(len(target), batch, target.size(1), -1).transpose(0, 1)
            errors = torch.linalg.vector_norm(prediction - full[:, target], dim=-1)
            sums.scatter_add_(1, target.flatten().expand(batch, -1), errors.flatten(1))
        return (sums / self.coverage).view(batch, self.side, self.side)
