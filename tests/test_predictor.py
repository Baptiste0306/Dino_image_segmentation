from pathlib import Path

import pytest
import torch
import yaml
from PIL import Image
from pydantic import ValidationError
from torch.nn.functional import smooth_l1_loss
from transformers import DINOv3ViTConfig, DINOv3ViTModel

from src.config import load_config
from src.data.multiblock import MaskCollator, apply_masks
from src.data.transforms import make_transforms
from src.models.dinov3_encoder import DINOv3Encoder
from src.models.predictor import JEPAPredictor


def test_defaults() -> None:
    """Check the ViT-S parameter budget and the example batch shape."""
    cfg = load_config()
    assert cfg.grid_size == 14
    dim = DINOv3ViTConfig().hidden_size
    predictor = JEPAPredictor(dim, cfg.grid_size, **cfg.predictor.model_dump())
    assert sum(p.numel() for p in predictor.parameters() if p.requires_grad) == 3_845_760
    assert "positions" in dict(predictor.named_buffers())
    assert predictor.mask_token.shape == (1, 1, 384)
    enc = [torch.arange(58).expand(2, -1)]
    pred = [torch.arange(58, 93).expand(2, -1) for _ in range(4)]
    assert predictor(torch.randn(2, 58, dim), enc, pred).shape == (8, 35, dim)


@pytest.mark.parametrize("section,key,value", [
    ("data", "crop_size", 225),
    ("mask", "max_attempts", 0),
    ("encoder", "freeze", False),
    ("predictor", "num_heads", 7),
    ("predictor", "unknown", 1),
    ("training", "batch_size", -1),
])
def test_invalid_yaml(tmp_path: Path, section: str, key: str, value: int | bool) -> None:
    """Reject inconsistent dimensions and invalid or misspelled fields."""
    data = load_config().model_dump()
    data[section][key] = value
    path = tmp_path / "invalid.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ValidationError):
        load_config(path)


def test_custom_pipeline(tmp_path: Path) -> None:
    """Change the grid, backbone width and predictor using a separate YAML."""
    data = load_config().model_dump()
    data["data"].update(crop_size=64, mean=[0, 0, 0], std=[1, 1, 1])
    data["mask"].update(patch_size=8, num_pred_masks=2, max_attempts=3)
    data["predictor"].update(embed_dim=48, num_heads=4, depth=1)
    path = tmp_path / "custom.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    cfg = load_config(path)
    torch.manual_seed(cfg.training.seed)
    transform = make_transforms(train=False, **cfg.data.transform_kwargs())
    batch = [transform(Image.new("L", (90, 80), v)) for v in (0, 100, 255)]
    assert batch[2].eq(1).all()
    collator = MaskCollator(cfg.data.crop_size, **cfg.mask.model_dump(), seed=cfg.training.seed)
    images, enc, pred = collator(batch)
    backbone = DINOv3ViTModel(DINOv3ViTConfig(
        image_size=64, patch_size=8, num_register_tokens=4,
        hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=4,
    ))
    with pytest.raises(ValueError, match="patch_size"):
        DINOv3Encoder(backbone, patch_size=16)
    encoder = DINOv3Encoder(backbone, patch_size=cfg.mask.patch_size)
    predictor = JEPAPredictor(encoder.output_dim, cfg.grid_size, **cfg.predictor.model_dump())
    assert len(predictor.blocks) == 1
    assert predictor.positions.shape == (64, 48)

    context = encoder(images, enc[0])
    full = encoder(images)
    targets = apply_masks(full, pred)
    predictions = predictor(context, enc, pred)
    assert predictions.shape == targets.shape == (6, pred[0].size(1), 32)

    # Compare every output row against its own image and target block.
    with torch.no_grad():
        for block, mask in enumerate(pred):
            for i in range(len(batch)):
                row = block * len(batch) + i
                single = predictor(context[i:i+1], [enc[0][i:i+1]], [mask[i:i+1]])
                torch.testing.assert_close(predictions[row], single[0])
                torch.testing.assert_close(targets[row], full[i, mask[i]])

    loss = smooth_l1_loss(predictions, targets)
    assert torch.isfinite(loss)
    loss.backward()
    grad = predictor.mask_token.grad
    assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0
    assert all(not p.requires_grad and p.grad is None for p in backbone.parameters())


@torch.no_grad()
def test_multiple_contexts() -> None:
    """Keep target, context and image order when two contexts are provided."""
    settings = load_config().predictor.model_dump()
    settings.update(embed_dim=16, depth=1, num_heads=2)
    predictor = JEPAPredictor(8, 4, **settings)
    enc = [torch.tensor([[0, 1], [1, 2]]), torch.tensor([[2, 3], [3, 4]])]
    pred = [torch.tensor([[6], [7]]), torch.tensor([[8], [9]])]
    context = torch.randn(4, 2, 8)
    expected = [
        predictor(chunk, [visible], [target])
        for target in pred
        for visible, chunk in zip(enc, context.chunk(2))
    ]
    torch.testing.assert_close(predictor(context, enc, pred), torch.cat(expected))
