import pytest
import torch
from PIL import Image

from src.config import load_config
from src.data.transforms import crop_box, make_transforms

DATA = load_config().data.transform_kwargs()


@pytest.mark.parametrize("mode, color", [("L", 128), ("RGB", (0, 80, 255)), ("L", 0)])
def test_slice_transform(mode: str, color: int | tuple[int, int, int]) -> None:
    """Check both pipelines on grayscale, RGB and black slices."""
    image = Image.new(mode, (80, 60))
    image.paste(color, (10, 5, 65, 50))
    evaluate = make_transforms(train=False, **DATA)
    output = evaluate(image)
    assert torch.equal(output, evaluate(image))
    for tensor in (output, make_transforms(**DATA)(image)):
        assert tensor.shape == (3, 224, 224)
        assert tensor.dtype == torch.float32
        assert torch.isfinite(tensor).all()


def test_crop_box() -> None:
    """Check the margin and preserve pixels touching the image edges."""
    image = Image.new("RGB", (12, 10))
    assert crop_box(image) == (0, 0, 12, 10)
    image.putpixel((6, 4), (0, 0, 1))
    assert crop_box(image) == (4, 2, 9, 7)
    image.putpixel((11, 9), (255, 0, 0))
    assert crop_box(image) == (4, 2, 12, 10)
    assert crop_box(image, margin=0) == (6, 4, 12, 10)


def test_normalization() -> None:
    """A single white pixel should fill the output when the margin is zero."""
    image = Image.new("L", (20, 10))
    image.putpixel((19, 9), 255)
    output = make_transforms(train=False, **{**DATA, "count_border_pixels": 0})(image)
    mean = torch.tensor([0.485, 0.456, 0.406])
    std = torch.tensor([0.229, 0.224, 0.225])
    expected = (1 - mean) / std
    torch.testing.assert_close(output, expected[:, None, None].expand_as(output))


def test_reject_high_bit_depth() -> None:
    """Prevent silent loss of MRI intensity information."""
    with pytest.raises(ValueError, match="8-bit"):
        make_transforms(**DATA)(Image.new("I;16", (20, 10)))
