from dataclasses import dataclass
from math import sqrt
from random import Random

import torch
from torch import Tensor
from torch.utils.data import get_worker_info


def apply_masks(tokens: Tensor, masks: list[Tensor]) -> Tensor:
    """Gather patch embeddings in mask-first, then image-first order."""
    if tokens.ndim != 3 or not masks:
        raise ValueError("Expected [B, N, D] tokens and at least one mask")
    batch, count, dim = tokens.shape
    selected = []
    for mask in masks:
        if mask.ndim != 2 or mask.shape != (batch, masks[0].size(1)) or not mask.numel():
            raise ValueError("Masks must share a non-empty [B, M] shape")
        if mask.dtype != torch.long or mask.device != tokens.device:
            raise ValueError("Masks must be long tensors on the tokens' device")
        if mask.min() < 0 or mask.max() >= count:
            raise ValueError("Patch index outside the grid")
        selected.append(tokens.gather(1, mask.unsqueeze(-1).expand(-1, -1, dim)))
    return torch.cat(selected)


@dataclass
class MaskCollator:
    """Batch complete images and sample rectangular patch masks on a square grid."""

    input_size: int
    patch_size: int
    num_enc_masks: int
    num_pred_masks: int
    enc_mask_scale: tuple[float, float]
    enc_mask_aspect_ratio: tuple[float, float]
    pred_mask_scale: tuple[float, float]
    pred_mask_aspect_ratio: tuple[float, float]
    allow_overlap: bool
    enc_min_keep: int
    max_attempts: int
    seed: int | None = None
    include_last_position: bool = True

    def __post_init__(self) -> None:
        """Build a row-major grid of patch indices."""
        if self.patch_size <= 0 or self.input_size % self.patch_size:
            raise ValueError("A positive patch size must divide the image size")
        self.side = self.input_size // self.patch_size
        if min(self.side - 1, self.num_enc_masks, self.num_pred_masks) < 1 or self.enc_min_keep < 0:
            raise ValueError("Invalid grid size, mask count or minimum context size")
        self.grid = torch.arange(self.side**2).reshape(self.side, self.side)
        self.rng = Random(self.seed)
        self.worker_id: int | None = None

    def _size(
        self, scale: tuple[float, float], ratio: tuple[float, float]
    ) -> tuple[int, int]:
        """Use one draw for both area and aspect ratio, as in MADJEPA."""
        if not (0 < scale[0] <= scale[1] <= 1 and 0 < ratio[0] <= ratio[1]):
            raise ValueError("Invalid block scale or aspect ratio")
        draw = self.rng.random()
        area = int(self.side**2 * (scale[0] + draw * (scale[1] - scale[0])))
        aspect = ratio[0] + draw * (ratio[1] - ratio[0])
        height = round(sqrt(area * aspect))
        width = round(sqrt(area / aspect))
        if min(height, width) == 0:
            raise ValueError("Block is too small for this grid")
        return min(height, self.side - 1), min(width, self.side - 1)

    def _block(self, size: tuple[int, int]) -> Tensor:
        """Include the last valid origin for both contexts and targets."""
        height, width = size
        stop = self.side + int(self.include_last_position)
        top = self.rng.randrange(stop - height)
        left = self.rng.randrange(stop - width)
        return self.grid[top:top + height, left:left + width].flatten()

    def _context(self, size: tuple[int, int], targets: Tensor) -> Tensor:
        """Try new positions without ever relaxing the overlap constraint."""
        for _ in range(self.max_attempts):
            indices = self._block(size)
            if not self.allow_overlap:
                indices = indices[~torch.isin(indices, targets)]
            if len(indices) > self.enc_min_keep:
                return indices
        raise ValueError(f"Could not keep more than {self.enc_min_keep} context patches")

    def __call__(self, batch: list[Tensor]) -> tuple[Tensor, list[Tensor], list[Tensor]]:
        """Share block sizes across the batch and sample positions per image."""
        worker = get_worker_info()
        if worker is not None and worker.id != self.worker_id:
            self.worker_id = worker.id
            self.rng.seed(worker.seed if self.seed is None else self.seed + worker.id)

        images = torch.stack(batch)
        if images.shape[1:] != (3, self.input_size, self.input_size):
            raise ValueError("Expected RGB images matching input_size")

        pred_size = self._size(self.pred_mask_scale, self.pred_mask_aspect_ratio)
        enc_size = self._size(self.enc_mask_scale, self.enc_mask_aspect_ratio)
        targets = []
        contexts = []
        for _ in batch:
            blocks = torch.stack([self._block(pred_size) for _ in range(self.num_pred_masks)])
            targets.append(blocks)
            for _ in range(self.num_enc_masks):
                contexts.append(self._context(enc_size, blocks))

        # Keep the first K visible indices in row-major order for every image.
        k = min(map(len, contexts))
        visible = torch.stack([mask[:k] for mask in contexts]).reshape(len(batch), -1, k)
        return images, list(visible.unbind(1)), list(torch.stack(targets).unbind(1))
