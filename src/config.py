from pathlib import Path
from typing import Annotated, Literal, Self

import yaml
from pydantic import (
    BaseModel, ConfigDict, Field, NonNegativeFloat, NonNegativeInt,
    PositiveFloat, PositiveInt, StrictBool, model_validator,
)

DEFAULT_PATH = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
Range = tuple[PositiveFloat, PositiveFloat]


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Data(Settings):
    dataset: Literal["bmad", "medianomaly"] = "medianomaly"
    crop_size: PositiveInt
    crop_scale: Range
    count_border_pixels: NonNegativeInt
    mean: tuple[float, float, float]
    std: tuple[PositiveFloat, PositiveFloat, PositiveFloat]

    def transform_kwargs(self) -> dict:
        """Pass only image preprocessing settings to torchvision."""
        return self.model_dump(exclude={"dataset"})


class Mask(Settings):
    patch_size: PositiveInt
    num_enc_masks: PositiveInt
    num_pred_masks: PositiveInt
    enc_mask_scale: Range
    enc_mask_aspect_ratio: Range
    pred_mask_scale: Range
    pred_mask_aspect_ratio: Range
    allow_overlap: StrictBool
    enc_min_keep: NonNegativeInt
    max_attempts: PositiveInt


class Encoder(Settings):
    model_name: str = Field(min_length=1)
    freeze: Literal[True]


class Predictor(Settings):
    embed_dim: PositiveInt
    depth: PositiveInt
    num_heads: PositiveInt
    mlp_ratio: PositiveFloat
    dropout: float = Field(ge=0, lt=1)
    init_std: PositiveFloat
    layer_norm_eps: PositiveFloat


class LearningRate(Settings):
    start: NonNegativeFloat
    peak: PositiveFloat
    final: NonNegativeFloat
    warmup_epochs: NonNegativeInt
    scheduler: Literal["cosine"]


class WeightDecay(Settings):
    start: NonNegativeFloat
    final: NonNegativeFloat
    scheduler: Literal["cosine"]


class Training(Settings):
    seed: NonNegativeInt
    batch_size: PositiveInt
    num_epochs: PositiveInt
    num_workers: NonNegativeInt
    pin_memory: StrictBool
    validation_ratio: float = Field(gt=0, lt=1)
    optimizer: Literal["AdamW"]
    loss: Literal["smooth_l1"]
    patience: PositiveInt
    mixed_precision: Literal["auto", "fp32"]
    learning_rate: LearningRate
    weight_decay: WeightDecay

    @model_validator(mode="after")
    def check_schedule(self) -> Self:
        """Reserve at least one epoch for cosine decay."""
        lr = self.learning_rate
        if lr.warmup_epochs >= self.num_epochs:
            raise ValueError("warmup_epochs must be smaller than num_epochs")
        if lr.peak < max(lr.start, lr.final):
            raise ValueError("The peak learning rate must be the highest rate")
        if self.weight_decay.final < self.weight_decay.start:
            raise ValueError("Weight decay must increase or remain constant")
        return self


class KMeansSettings(Settings):
    n_clusters: PositiveInt
    batch_size: PositiveInt
    max_iter: PositiveInt
    n_init: PositiveInt
    random_state: NonNegativeInt


class JEPASettings(Settings):
    num_masks: PositiveInt
    masks_per_batch: PositiveInt
    seed: NonNegativeInt
    distance: Literal["l2"]
    aggregation: Literal["mean"]


class Postprocessing(Settings):
    interpolation: Literal["bilinear"]
    gaussian_sigma: NonNegativeFloat
    exclude_background: StrictBool


Quantile = Annotated[float, Field(gt=0, lt=1)]


CalibrationSource = Literal["train", "validation", "train_validation"]


class Calibration(Settings):
    source: CalibrationSource = "train_validation"
    threshold_quantile: Quantile
    sensitivity_quantiles: list[Quantile] = Field(min_length=1)


class Exploration(Settings):
    quantile_range: tuple[Quantile, Quantile]
    min_tumor_pixels: PositiveInt
    curve_steps: int = Field(ge=2)

    @model_validator(mode="after")
    def check_range(self) -> Self:
        if self.quantile_range[0] >= self.quantile_range[1]:
            raise ValueError("Expected increasing quantile bounds")
        return self


class Evaluation(Settings):
    exploration: Exploration
    batch_size: PositiveInt
    kmeans: KMeansSettings
    jepa: JEPASettings
    postprocessing: Postprocessing
    calibration: Calibration
    num_visualizations: PositiveInt

    @model_validator(mode="before")
    @classmethod
    def from_snapshot(cls, values: object) -> object:
        """Use current evaluation defaults for checkpoints predating CPU exploration."""
        if isinstance(values, dict) and "exploration" not in values and "save_anomaly_maps" in values:
            return _evaluation_defaults()
        if isinstance(values, dict) and "pixel_threshold" in values.get("exploration", {}):
            options = {**_evaluation_defaults()["exploration"], **values["exploration"]}
            options.pop("pixel_threshold")
            return {**values, "exploration": options}
        return values


def _evaluation_defaults() -> dict:
    """Read the evaluation section independently of training settings."""
    return yaml.safe_load(DEFAULT_PATH.read_text(encoding="utf-8"))["evaluation"]


def _default_evaluation() -> Evaluation:
    """Supply current evaluation settings for older training experiments."""
    return Evaluation.model_validate(_evaluation_defaults())


class Config(Settings):
    data: Data
    mask: Mask
    encoder: Encoder
    predictor: Predictor
    training: Training
    evaluation: Evaluation = Field(default_factory=_default_evaluation)

    @property
    def grid_size(self) -> int:
        """Return the number of patches along one image edge."""
        return self.data.crop_size // self.mask.patch_size

    @model_validator(mode="after")
    def check_dimensions(self) -> Self:
        """Check constraints shared by preprocessing, masks and attention."""
        mask, pred = self.mask, self.predictor
        if self.data.crop_size % mask.patch_size or self.grid_size < 2:
            raise ValueError("crop_size must contain at least two whole patches per side")
        if mask.enc_min_keep >= (self.grid_size - 1) ** 2:
            raise ValueError("enc_min_keep leaves no valid context")
        for low, high in (self.data.crop_scale, mask.enc_mask_scale, mask.pred_mask_scale):
            if not low <= high <= 1:
                raise ValueError("Scale bounds must be ordered and at most 1")
        for low, high in (mask.enc_mask_aspect_ratio, mask.pred_mask_aspect_ratio):
            if low > high:
                raise ValueError("Aspect ratio bounds must be ordered")
        if pred.embed_dim % 4 or pred.embed_dim % pred.num_heads:
            raise ValueError("embed_dim must be divisible by 4 and num_heads")
        if int(pred.embed_dim * pred.mlp_ratio) < 1:
            raise ValueError("mlp_ratio produces an empty hidden layer")
        return self


def load_config(path: str | Path = DEFAULT_PATH) -> Config:
    """Load and validate one YAML file without initializing any models."""
    with Path(path).open(encoding="utf-8") as file:
        return Config.model_validate(yaml.safe_load(file))
