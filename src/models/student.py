from math import sqrt

import torch
from torch import Tensor, nn

from src.config import Distillation
from src.models.predictor import _positions


class Student(nn.Module):
    """Small ViT trained from scratch to reproduce the teacher's patch embeddings."""

    def __init__(
        self, teacher_dim: int, grid_size: int, patch_size: int, settings: Distillation,
        *, channels: int = 3, layer_norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        dim = settings.embed_dim
        self.grid_size = grid_size
        self.patch_embed = nn.Conv2d(channels, dim, kernel_size=patch_size, stride=patch_size)
        self.register_buffer("positions", _positions(grid_size, dim))
        self.blocks = nn.ModuleList(
            nn.TransformerEncoderLayer(
                d_model=dim, nhead=settings.num_heads,
                dim_feedforward=int(dim * settings.mlp_ratio), dropout=0.0,
                activation="gelu", layer_norm_eps=layer_norm_eps,
                batch_first=True, norm_first=True,
            )
            for _ in range(settings.depth)
        )
        self.norm = nn.LayerNorm(dim, eps=layer_norm_eps)
        self.project_out = nn.Linear(dim, teacher_dim)
        self._initialize(settings.init_std)

    @torch.no_grad()
    def _initialize(self, std: float) -> None:
        """Same initialization as the JEPA predictor."""
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Conv2d)):
                nn.init.trunc_normal_(module.weight, std=std)
                nn.init.zeros_(module.bias)
        for depth, block in enumerate(self.blocks, start=1):
            nn.init.trunc_normal_(block.self_attn.in_proj_weight, std=std)
            block.self_attn.out_proj.weight.div_(sqrt(2 * depth))
            block.linear2.weight.div_(sqrt(2 * depth))

    def forward(self, images: Tensor) -> Tensor:
        """Map [B, C, H, W] images to [B, N, D] patch embeddings in row-major order."""
        tokens = self.patch_embed(images).flatten(2).transpose(1, 2)
        if tokens.size(1) != self.grid_size**2:
            raise ValueError("Image size does not match the student's patch grid")
        tokens = tokens + self.positions
        for block in self.blocks:
            tokens = block(tokens)
        return self.project_out(self.norm(tokens))


def distillation_score(student: Student, images: Tensor, full: Tensor, side: int) -> Tensor:
    """L2 distance between student and teacher at each patch, shaped [B, side, side]."""
    prediction = student(images).float()
    errors = torch.linalg.vector_norm(prediction - full.float(), dim=-1)
    return errors.view(len(images), side, side)
