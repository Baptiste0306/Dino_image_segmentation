import pytest
import torch
from PIL import Image

from src.config import Intensity, load_config
from src.data.transforms import augment_intensity, crop_box, make_transforms

DATA = load_config().data.transform_kwargs()


@pytest.mark.parametrize(("experiment", "expected"), [
    ("baseline", [0.2, 1.0]),
    ("EXP-01", [0.22, 1.0]),
    ("EXP-02", [0.24, 0.96]),
    ("EXP-03", [0.2 ** 0.8, 1.0]),
    ("EXP-04", [0.259 ** 0.8, 0.961 ** 0.8]),
])
def test_intensity(experiment: str, expected: list[float]) -> None:
    settings = Intensity(experiment=experiment, brightness=(1.1, 1.1),
                         contrast=(0.9, 0.9), gamma=(0.8, 0.8))
    image = torch.tensor([0., 0.2, 1.]).expand(3, 1, 3)
    result = augment_intensity(image, settings)
    torch.testing.assert_close(result, torch.tensor([0., *expected]).expand_as(image))
    black = torch.zeros_like(image)
    assert torch.equal(augment_intensity(black, settings), black)


def test_intensity_before_normalization_only_in_training() -> None:
    settings = Intensity(experiment="EXP-03", gamma=(0.8, 0.8))
    image = Image.new("L", (32, 32), 64)
    baseline = make_transforms(train=False, **DATA)(image)
    assert torch.equal(make_transforms(train=False, intensity=settings, **DATA)(image), baseline)
    result = make_transforms(train=True, intensity=settings, **DATA)(image)
    expected = ((64 / 255) ** 0.8 - torch.tensor(DATA["mean"])) / torch.tensor(DATA["std"])
    torch.testing.assert_close(result, expected[:, None, None].expand_as(result))


def test_invalid_intensity() -> None:
    with pytest.raises(ValueError, match="ordered"):
        Intensity(contrast=(1.15, 0.85))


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
