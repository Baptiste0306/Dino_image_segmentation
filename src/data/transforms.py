from functools import partial

from PIL import Image
from torchvision import transforms


def drop_alpha(image: Image.Image) -> Image.Image:
    """Discard BMAD transparency without blending it into the MRI intensities."""
    return image.convert("RGB") if image.mode == "RGBA" else image


def crop_box(image: Image.Image, margin: int = 2) -> tuple[int, int, int, int]:
    """Return the bounds of non-black pixels with a margin on each side."""
    image = drop_alpha(image)
    if image.mode not in ("L", "RGB"):
        raise ValueError(f"Expected an 8-bit L, RGB or RGBA image, got {image.mode}")
    if margin < 0:
        raise ValueError("The crop margin must be non-negative")

    bounds = image.getbbox()
    if bounds is None:
        # A black slice has no foreground, so keep the entire image.
        return (0, 0, image.width, image.height)

    left, top, right, bottom = bounds
    # Pillow excludes the right and bottom edges from the crop.
    return (
        max(0, left - margin),
        max(0, top - margin),
        min(image.width, right + margin),
        min(image.height, bottom + margin),
    )


def _prepare_slice(image: Image.Image, margin: int) -> Image.Image:
    """Trim black borders and give grayscale slices three identical channels."""
    return image.crop(crop_box(image, margin)).convert("RGB")


def make_transforms(
    train: bool = True,
    *,
    crop_size: int,
    crop_scale: tuple[float, float],
    count_border_pixels: int,
    mean: tuple[float, float, float],
    std: tuple[float, float, float],
) -> transforms.Compose:
    """Build the training or deterministic preprocessing pipeline for DINOv3."""
    bicubic = transforms.InterpolationMode.BICUBIC
    if train:
        resize = transforms.RandomResizedCrop(
            crop_size, scale=crop_scale, interpolation=bicubic
        )
    else:
        resize = transforms.Resize((crop_size, crop_size), interpolation=bicubic)

    return transforms.Compose([
        partial(_prepare_slice, margin=count_border_pixels),
        resize,
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
