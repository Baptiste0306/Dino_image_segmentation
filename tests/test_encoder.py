import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader
from transformers import AutoModel, DINOv3ViTConfig, DINOv3ViTModel

from src.config import load_config
from src.data.multiblock import MaskCollator, apply_masks
from src.data.transforms import make_transforms
from src.models.dinov3_encoder import DINOv3Encoder


@pytest.fixture(scope="module")
def encoder() -> DINOv3Encoder:
    """Build a small real DINOv3 without downloading any weights."""
    torch.manual_seed(42)
    config = DINOv3ViTConfig(
        image_size=224, patch_size=16, hidden_size=32, intermediate_size=64,
        num_hidden_layers=2, num_attention_heads=4, num_register_tokens=4,
    )
    return DINOv3Encoder(DINOv3ViTModel(config))


def test_all_patches(encoder: DINOv3Encoder) -> None:
    """T03: keeping every patch must match the native forward."""
    images = torch.randn(2, 3, 224, 224)
    indices = torch.arange(196).expand(2, -1)
    torch.testing.assert_close(encoder(images, indices), encoder(images))


def test_positions_per_image(encoder: DINOv3Encoder) -> None:
    """T04: different patch layouts must keep independent rotary positions."""
    images = torch.randn(2, 3, 224, 224)
    indices = torch.tensor([[0, 1, 2, 3], [4, 51, 120, 194]])
    separate = [encoder(images[i:i+1], indices[i:i+1]) for i in range(2)]
    torch.testing.assert_close(encoder(images, indices), torch.cat(separate), atol=1e-6, rtol=1e-5)


def test_hidden_patch(encoder: DINOv3Encoder) -> None:
    """T05: only the full pass can see changes in the first patch."""
    image = torch.randn(1, 3, 224, 224)
    changed = image.clone()
    changed[:, :, :16, :16] += 5
    visible = torch.tensor([[1, 3, 8, 22]])
    assert torch.equal(encoder(image, visible), encoder(changed, visible))
    assert not torch.allclose(encoder(image), encoder(changed))


def test_frozen_context(encoder: DINOv3Encoder) -> None:
    """T06: check the token count at the first attention block."""
    torch.nn.Sequential(encoder).train()
    assert not any(module.training for module in encoder.modules())
    assert not any(p.requires_grad for p in encoder.parameters())
    lengths = []
    first = encoder.backbone.model.layer[0]
    with first.register_forward_pre_hook(lambda module, args: lengths.append(args[0].size(1))):
        output = encoder(torch.randn(1, 3, 224, 224), torch.tensor([[1, 5, 6]]))
    assert lengths == [3 + 5]
    assert not output.requires_grad and not output.is_inference()


def check_batch(encoder: DINOv3Encoder) -> None:
    """T07: track each target back to its image and original patch indices."""
    cfg = load_config()
    transform = make_transforms(train=False, **cfg.data.transform_kwargs())
    slices = [transform(Image.new("L", (80, 60), value)) for value in (80, 180)]
    collator = MaskCollator(cfg.data.crop_size, **cfg.mask.model_dump(), seed=cfg.training.seed)
    loader = DataLoader(slices, batch_size=2, collate_fn=collator)
    images, enc, pred = next(iter(loader))
    full = encoder(images)
    context = encoder(images, enc[0])
    targets = apply_masks(full, pred)
    print("full, context, targets:", full.shape, context.shape, targets.shape)
    dim = encoder.backbone.config.hidden_size
    assert full.shape == (2, 196, dim)
    assert context.shape == (2, enc[0].size(1), dim)
    assert targets.shape == (8, pred[0].size(1), dim)
    for block, mask in enumerate(pred):
        for image in range(2):
            assert torch.equal(targets[2 * block + image], full[image, mask[image]])


def test_pipeline(encoder: DINOv3Encoder) -> None:
    """Run the complete batch with random weights."""
    check_batch(encoder)


def test_meta_cached() -> None:
    """Run the same batch only if the Meta checkpoint is available locally."""
    try:
        model = AutoModel.from_pretrained(
            load_config().encoder.model_name, local_files_only=True
        )
    except OSError as error:
        pytest.skip(f"Meta checkpoint unavailable locally: {error}")
    assert model.config.hidden_size == 384
    check_batch(DINOv3Encoder(model))


def test_invalid_inputs(encoder: DINOv3Encoder) -> None:
    """Reject invalid patch indices, shapes and image types."""
    images = torch.randn(1, 3, 224, 224)
    for mask in (torch.tensor([[-1]]), torch.tensor([[196]]), torch.ones(1, 2), torch.ones(2, 1)):
        with pytest.raises(ValueError):
            encoder(images, mask)
    with pytest.raises(ValueError):
        encoder(images.byte())
    with pytest.raises(ValueError):
        encoder(images[:, :, :-1])
