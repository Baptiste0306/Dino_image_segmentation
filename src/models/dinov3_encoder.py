import torch
from torch import Tensor, nn
from transformers import DINOv3ViTModel

from src.data.multiblock import apply_masks


class DINOv3Encoder(nn.Module):
    """Use one frozen DINOv3 for full-image and visible-context embeddings."""

    def __init__(self, backbone: DINOv3ViTModel, *, patch_size: int | None = None) -> None:
        """Freeze all weights and count the CLS and register tokens."""
        super().__init__()
        kernel = backbone.embeddings.patch_embeddings.kernel_size
        if patch_size is not None and kernel != (patch_size, patch_size):
            raise ValueError("Mask patch_size must match the DINOv3 patch projection")
        self.output_dim = backbone.config.hidden_size
        self.backbone = backbone.requires_grad_(False)
        self.prefix = 1 + backbone.config.num_register_tokens
        self.eval()

    def train(self, mode: bool = True) -> "DINOv3Encoder":
        """Stay in evaluation mode even when the parent starts training."""
        super().train(False)
        return self

    @torch.no_grad()
    def forward(self, images: Tensor, indices: Tensor | None = None) -> Tensor:
        """Return normalized patch tokens for all or only the visible positions."""
        model = self.backbone
        weights = model.embeddings.patch_embeddings.weight
        if images.ndim != 4 or images.size(1) != model.config.num_channels:
            raise ValueError("Expected images shaped [B, C, H, W]")
        if not images.is_floating_point() or images.device != weights.device:
            raise ValueError("Expected floating-point images on the backbone's device")
        height, width = images.shape[-2:]
        ph, pw = weights.shape[-2:]
        if not images.numel() or height % ph or width % pw:
            raise ValueError("Images must contain a whole number of patches")

        images = images.to(weights.dtype)
        if indices is None:
            return model(images).last_hidden_state[:, self.prefix:]

        # Patch projection is local. Remove hidden patches before attention.
        tokens = model.embeddings(images)
        visible = apply_masks(tokens[:, self.prefix:], [indices])
        tokens = torch.cat((tokens[:, :self.prefix], visible), dim=1)

        # Keep each image's original positions and broadcast over attention heads.
        cos, sin = model.rotary_emb(images)
        positions = (cos[indices].unsqueeze(1), sin[indices].unsqueeze(1))
        encoded = model.model(tokens, position_embeddings=positions)
        return model.norm(encoded.last_hidden_state)[:, self.prefix:]
