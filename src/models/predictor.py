from math import sqrt

import torch
from torch import Tensor, nn

from src.data.multiblock import apply_masks


def _positions(grid_size: int, embed_dim: int) -> Tensor:
    """Encode column then row for each patch in row-major order."""
    if embed_dim % 4:
        raise ValueError("2D sine/cosine positions require embed_dim divisible by 4")
    quarter = embed_dim // 4
    frequencies = 10000 ** (-torch.arange(quarter, dtype=torch.float32) / quarter)
    angles = torch.arange(grid_size)[:, None] * frequencies
    axis = torch.cat((angles.sin(), angles.cos()), dim=1)
    indices = torch.arange(grid_size**2)
    return torch.cat((axis[indices % grid_size], axis[indices // grid_size]), dim=1)


class JEPAPredictor(nn.Module):
    """Predict hidden patch embeddings from visible tokens and patch indices."""

    def __init__(
        self,
        backbone_dim: int,
        grid_size: int,
        *,
        embed_dim: int,
        depth: int,
        num_heads: int,
        mlp_ratio: float,
        dropout: float,
        init_std: float,
        layer_norm_eps: float,
    ) -> None:
        """Build independent pre-norm blocks and one shared mask token."""
        super().__init__()
        self.project_in = nn.Linear(backbone_dim, embed_dim)
        self.register_buffer("positions", _positions(grid_size, embed_dim))
        self.mask_token = nn.Parameter(torch.empty(1, 1, embed_dim))
        self.blocks = nn.ModuleList(
            nn.TransformerEncoderLayer(
                d_model=embed_dim,
                nhead=num_heads,
                dim_feedforward=int(embed_dim * mlp_ratio),
                dropout=dropout,
                activation="gelu",
                layer_norm_eps=layer_norm_eps,
                batch_first=True,
                norm_first=True,
            )
            for _ in range(depth)
        )
        self.norm = nn.LayerNorm(embed_dim, eps=layer_norm_eps)
        self.project_out = nn.Linear(embed_dim, backbone_dim)
        self._initialize(init_std)

    @torch.no_grad()
    def _initialize(self, std: float) -> None:
        """Initialize projections and scale residual outputs by block depth."""
        nn.init.trunc_normal_(self.mask_token, std=std)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=std)
                nn.init.zeros_(module.bias)
        for depth, block in enumerate(self.blocks, start=1):
            # PyTorch stores the three QKV weights in a single parameter.
            nn.init.trunc_normal_(block.self_attn.in_proj_weight, std=std)
            block.self_attn.out_proj.weight.div_(sqrt(2 * depth))
            block.linear2.weight.div_(sqrt(2 * depth))

    def forward(
        self, context: Tensor, masks_enc: list[Tensor], masks_pred: list[Tensor]
    ) -> Tensor:
        """Return predictions ordered by target block, context mask, then image."""
        if not masks_enc or not masks_pred:
            raise ValueError("Both context and target masks are required")
        batch, visible = masks_enc[0].shape
        if context.ndim != 3 or context.shape[:2] != (len(masks_enc) * batch, visible):
            raise ValueError("Context must match the visible masks in mask-first order")

        positions = self.positions.expand(batch, -1, -1)
        context = self.project_in(context) + apply_masks(positions, masks_enc)

        # Repeat the whole batch for each target, preserving apply_masks order.
        context = context.repeat(len(masks_pred), 1, 1)
        target_masks = [mask for mask in masks_pred for _ in masks_enc]
        hidden = self.mask_token + apply_masks(positions, target_masks)

        # [P * B, K + M, D] for one context mask.
        tokens = torch.cat((context, hidden), dim=1)
        for block in self.blocks:
            tokens = block(tokens)
        return self.project_out(self.norm(tokens)[:, visible:])
