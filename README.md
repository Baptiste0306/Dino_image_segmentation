# Brain MRI Anomaly Localization with Frozen DINOv3 and Masked Latent Prediction

Can a small predictor trained on 2D brain MRI slices with no visible lesion
localize tumors by predicting the DINOv3 embeddings of hidden regions from
the surrounding tissue?

**Current scope** — A frozen DINOv3 produces aligned context and target
embeddings. A randomly initialized JEPA predictor estimates the hidden
embeddings. The training loop updates only the predictor and saves one
checkpoint per completed epoch plus the best validation checkpoint.
The [evaluation pipeline](src/evaluation/evaluate.py) compares this predictor
with global K-Means on the same frozen features. Tests use synthetic data.
Real MRI training and evaluation remain unverified.

## Train on Colab

Open [training.ipynb](notebooks/training.ipynb) once this revision is available
on GitHub. Use Python 3.11+ and a CUDA runtime. Accept the DINOv3 model
license, store a read token as `HF_TOKEN` in Colab Secrets and allow the
notebook to access it. Keep outputs private and clear them before sharing.
Extract the [MedIAnomaly archive](https://zenodo.org/records/12677223) to
local runtime storage. The expected path is `/content/BraTS2021/train/*.png`.
Mount Drive for persistent experiment files.

```python
from src.config import load_config
from src.training.train import train

config = load_config("configs/default.yaml")
results = train(
    config=config,
    data_dir="/content/BraTS2021",
    output_dir="/content/drive/MyDrive/MADJEPA/experiment_01",
    resume_from=None,
)
```

Use a new output directory for each run. After a disconnect, restore the
same local files, mount Drive and run notebook steps 1–5 and 11. Use
`load_config(output_dir / "config.yaml")` and pass
`resume_from=output_dir / "last_checkpoint.pt"` with the same output directory
(as a `Path`). An unfinished epoch restarts from its beginning. Keep the
same model revision, software, hardware and worker count for reproducibility.
A digest checks filenames and split order, not file contents.

| Experiment file | Contents |
| --- | --- |
| `config.yaml` | Validated settings used by the run |
| `last_checkpoint.pt` | Predictor, AdamW, scaler, random streams, completed epoch, schedule position, split digest, history, patience and backbone reference |
| `best_checkpoint.pt` | Same state at the lowest validation loss |
| `metrics.csv` | Image-weighted losses, final LR and decay of each epoch, train + validation seconds, training images/s and peak CUDA MiB when available |
| `loss_curve.png` | Train and validation losses across completed epochs |

The frozen weights are loaded once per run from Hugging Face and omitted
from checkpoints. On resume, the global iteration and steps per epoch
restore both schedules without replaying past batches. The CSV and plot
are regenerated from checkpoint history. The notebook benchmark includes
data loading, forward and backward passes. It excludes optimizer updates,
so the first full training step may need additional memory.

## Configuration

Edit [configs/default.yaml](configs/default.yaml) to change preprocessing,
mask sampling, the encoder checkpoint, predictor or training
settings. `load_config()` uses PyYAML and Pydantic to validate the file.
Pass a path to load a different experiment. Unknown keys are rejected.
The components take explicit arguments so that no model reads YAML.

The grid side is `data.crop_size // mask.patch_size`. The patch size must
match the checkpoint. `encoder.freeze` must stay true for this experiment.
The backbone supplies the input and output width. The predictor's internal
width must be divisible by four and by its attention head count.
The [MADJEPA BraTS settings](https://github.com/Sabina085/madjepa/blob/main/configs/train_ijepa/BraTS2021_slice.yaml)
use AdamW. Our [schedules](src/training/optim.py) follow the original
[per-iteration updates](https://github.com/Sabina085/madjepa/blob/main/src/utils/schedulers.py).
The first batch uses step 1. Learning rate warms linearly from 0.0002 to
0.001 over three epochs, then follows a cosine to 0.000001 at epoch 20.
Weight decay rises from 0.04 to 0.4 across all steps except for biases
and one-dimensional parameters, which always have zero decay.

The default patience is 20 consecutive epochs without improvement.
Reduce it to stop earlier within a 20-epoch run. Automatic precision selects
native CUDA BF16, CUDA FP16 with gradient scaling, or FP32. Set
`mixed_precision: fp32` to disable autocast. Smooth L1 is computed in FP32.
There is no EMA or distributed training.

## Training and validation data

Following the [MedIAnomaly loader](https://github.com/caiyu6666/MedIAnomaly/blob/main/reconstruction/dataloaders/dataload.py),
[the dataset](src/data/dataset.py) opens only normal slices directly under
`train/` on demand. The `test/normal`, `test/tumor` and `test/annotation`
directories are never scanned. The default split reserves 10% of shuffled
patient groups (at least one) for validation. Slice counts can differ across
patients. Recognized names include `BraTS2021_01234_flair_80.png`,
`patient_12_slice_3.png` and `case12_3.png`. Unknown names generate a warning
and are split individually. Verify the naming convention before interpreting
validation results. A single known patient cannot form two independent sets.

Training crops, masks and order vary by epoch. Validation uses a fixed
resize, fixed order and repeatable mask streams for each worker.

## Slice preprocessing

[`make_transforms`](src/data/transforms.py) accepts an 8-bit grayscale or RGB
Pillow image. It trims black borders, keeps a two-pixel margin where possible
and converts the crop to RGB. Fully black slices keep their original bounds.

- **Training** uses a random bicubic crop with a requested area of 80–100%.
- **Evaluation** uses a deterministic bicubic resize of the entire trimmed
  slice. [MADJEPA](https://github.com/Sabina085/madjepa/blob/61fa996e87d9029cde242ae0835c52ce7446498f/src/train.py)
  uses the same random crop for training and validation.

Both modes return a normalized float32 tensor of shape `[3, 224, 224]`.
Do not normalize it again with an image processor.

To map evaluation results back to the original slice, call `crop_box(image)`
with the same margin. Resize the anomaly map to `(right - left, bottom - top)`
and place it at `(left, top)` on the original canvas. The right and bottom
coordinates are exclusive.

Run the CPU tests with [uv](https://docs.astral.sh/uv/). The first run
installs the dependencies in an isolated environment.

```sh
uv run --no-project --with-requirements requirements.txt python -m pytest -q
```

## One encoder, two passes

Following [I-JEPA](https://arxiv.org/abs/2301.08243), the prediction task
operates on patch embeddings. The first stage of
[MADJEPA](https://github.com/Sabina085/madjepa/tree/61fa996e87d9029cde242ae0835c52ce7446498f)
trains a context encoder and updates a target encoder using an exponential
moving average of the context weights. We will use one frozen
[DINOv3 ViT-S/16](https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m)
for both passes. Its weights stay fixed throughout the experiment.

Each 224 × 224 image contains a 14 × 14 grid of 16 × 16 patches.
We sample four target blocks and remove their union from the visible context.

```mermaid
flowchart TD
    I["Normalized slices [B, 3, 224, 224]"] --> C["Context pass · frozen DINOv3"]
    I --> F["Full pass · same frozen DINOv3"]
    V["Visible indices [B, K]"] --> C
    C --> O["Context embeddings [B, K, 384]"]
    F --> A["All patch embeddings [B, 196, 384]"]
    A --> G["Gather target patches"]
    T["4 sets of target indices [B, M] each"] --> G
    G --> R["Target embeddings [4B, M, 384]"]
    O --> P["Trainable JEPA predictor"]
    V --> P
    T --> P
    P --> Y["Predictions [4B, M, 384]"]
    R --> L["Smooth L1 loss"]
    Y --> L
```

The timing of the selection matters. In the context pass, we keep only
visible patches **before the first attention block**, preserving their
original grid positions. This prevents hidden pixels from influencing the
context. In the full pass, every patch sees the whole image before we
select the targets. Both outputs exclude the class token and four registers.

`B` is the batch size. The number of visible patches `K` and patches per
target block `M` can change between batches. Targets are grouped by block,
then by image. For example, with two images, the first two rows contain
block 0 for images 0 and 1. The next two contain block 1 for the same images.

### Mask sampling

[`MaskCollator`](src/data/multiblock.py) accepts image tensors only.
It follows the [MADJEPA sampling rules](https://github.com/Sabina085/madjepa/blob/61fa996e87d9029cde242ae0835c52ce7446498f/src/masks/multiblock.py).
The exclusive placement bounds give a 13 × 13 initial context in the top
left. The last row and column never receive targets. Target blocks can
overlap each other. After removing their union, we keep the first K visible
indices in row order, where K is the shortest context in the batch.
If 20 attempts fail to keep more than 10 patches, we raise an error
instead of relaxing the overlap constraint.

For reproducible masks, set `seed` and keep the worker count fixed.
Each worker uses its own Python random stream. This reproduces the sampling
rule without matching the original PyTorch random sequence. With a fixed
seed, a new worker repeats its stream. The training loader uses fresh worker seeds instead.

### Predictor

[The predictor](src/models/predictor.py) follows MADJEPA's
[VisionTransformerPredictor](https://github.com/Sabina085/madjepa/blob/main/src/models/vision_transformer.py).
It projects the visible tokens and adds fixed 2D sine/cosine positions.
For each target block it appends copies of one trainable mask token with
their original positions. Only indices enter from the target branch.
Two native PyTorch pre-norm Transformer blocks with GELU process the sequence.
After final normalization, only the M hidden outputs are projected back to
the backbone width. With ViT-S/16 this gives **3,845,760 trainable parameters**.

For multiple context masks, concatenate the separate masked encoder outputs
in context-mask order. Predictions are ordered by target, context, image.
Repeat each target mask once per context before calling `apply_masks` on
the full tokens. The example below handles both cases.

### Encoder and Colab example

[`DINOv3Encoder`](src/models/dinov3_encoder.py) uses the
[Transformers implementation](https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/models/dinov3_vit/modeling_dinov3_vit.py).
MADJEPA calls native DINOv3 blocks through the torch.hub implementation.
Here the masked pass calls the Hugging Face encoder stack with cosine and
sine tensors shaped `[B, 1, K, head_dim]`. Each image keeps its own positions.
The wrapper depends on Transformers internals. The CPU tests used
Transformers 5.27.1, PyTorch 2.16.0 and torchvision 0.29.2.

In Colab, start in the project root and install the tested Transformers version
before importing it. The example uses synthetic slices and a small randomly
initialized model. Run this cell first.

```python
%pip install -q transformers==5.27.1 pyyaml "pydantic>=2"
```

```python
import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader
from transformers import DINOv3ViTConfig, DINOv3ViTModel
from src.config import load_config
from src.models.predictor import JEPAPredictor
from src.data.transforms import make_transforms
from src.data.multiblock import MaskCollator, apply_masks
from src.models.dinov3_encoder import DINOv3Encoder

cfg = load_config()
torch.manual_seed(cfg.training.seed)
backbone = DINOv3ViTModel(DINOv3ViTConfig(
    hidden_size=32, intermediate_size=64, num_hidden_layers=2,
    num_attention_heads=4, num_register_tokens=4, patch_size=cfg.mask.patch_size,
    image_size=cfg.data.crop_size,
))
encoder = DINOv3Encoder(backbone, patch_size=cfg.mask.patch_size)
predictor = JEPAPredictor(encoder.output_dim, cfg.grid_size, **cfg.predictor.model_dump())
transform = make_transforms(train=False, **cfg.data.model_dump())
slices = []
for intensity in (80, 180):
    image = Image.new("L", (224, 224))
    ImageDraw.Draw(image).ellipse((30, 10, 194, 214), fill=intensity)
    slices.append(transform(image))

collator = MaskCollator(cfg.data.crop_size, **cfg.mask.model_dump(), seed=cfg.training.seed)
loader = DataLoader(slices, batch_size=2, collate_fn=collator)
images, enc, pred = next(iter(loader))
full = encoder(images)
context = torch.cat([encoder(images, mask) for mask in enc])
predictions = predictor(context, enc, pred)
targets = apply_masks(full, [mask for mask in pred for _ in enc])
assert predictions.shape == targets.shape
loss = torch.nn.functional.smooth_l1_loss(predictions, targets)
loss.backward()
print(full.shape, context.shape, predictions.shape)
```

The offline CPU test with this configuration produced `[2, 196, 32]`,
`[2, 58, 32]` and `[8, 35, 32]`. To try the pretrained model after obtaining
access and signing in, replace the random backbone construction with:

```python
from transformers import AutoModel
backbone = AutoModel.from_pretrained(cfg.encoder.model_name)
```

The pretrained model uses 384 features per patch. The optional local test
looks for cached weights only. Keep checkpoints and credentials outside Git.

Visualize the first slice in transformed coordinates. Green marks context,
red marks targets and blue marks unused patches.

```python
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

labels = torch.zeros(cfg.grid_size**2, dtype=torch.long)
labels[enc[0][0]] = 1
for mask in pred:
    labels[mask[0]] = 2
plt.imshow(images[0, 0] * 0.229 + 0.485, cmap="gray", vmin=0, vmax=1)
plt.imshow(labels.view(cfg.grid_size, cfg.grid_size), extent=plt.gca().images[0].get_extent(),
           cmap=ListedColormap(["royalblue", "limegreen", "red"]),
           interpolation="nearest", alpha=0.35)
plt.axis("off")
plt.show()
```

## Compare K-Means and JEPA

**Primary endpoint: pooled pixel average precision (AP).** Does predicting
a patch from its context localize tumors better than measuring its distance
to normal embedding clusters? A high error is an anomaly hypothesis, not a
clinical diagnosis. A patient with a tumor can have slices without visible
lesions.

Use [evaluation.ipynb](notebooks/evaluation.ipynb) in a fresh Colab session.
The notebook needs the repository revision with the evaluation code, access
to the same Hugging Face model, the extracted local data and the experiment's
`config.yaml` and `best_checkpoint.pt`. No training session is required.
For a local Python environment install `pip install -r requirements.txt`.

```python
from src.evaluation.evaluate import evaluate

results = evaluate(
    experiment_dir="/content/drive/MyDrive/MADJEPA/experiment_01",
    data_dir="/content/BraTS2021",
    checkpoint="best_checkpoint.pt",
    output_dir="/content/drive/MyDrive/MADJEPA/experiment_01/evaluation",
)
print(results)
```

The checkpoint must have been chosen using training validation loss.
Older experiment YAML files without an `evaluation` section inherit it from
[the defaults](configs/default.yaml). To customize evaluation, copy that
section into the experiment YAML and edit only its evaluation fields.
Use a fresh output directory for each protocol. Never select settings
based on test scores. If CUDA memory is limited, reduce
`evaluation.jepa.masks_per_batch` or `evaluation.batch_size`.

### Data and leakage controls

The original training loaders reconstruct the split and its filename/order
digest is compared with the checkpoint **before fitting**. The baseline
uses only the training subset. Both cutoffs are written to `thresholds.json`
before `evaluate()` opens the test folders. The optional notebook preflight
checks filename pairs and image dimensions without computing predictions.

The [MedIAnomaly loader](https://github.com/caiyu6666/MedIAnomaly/blob/main/reconstruction/dataloaders/dataload.py)
pairs `test/tumor/*flair*.png` with `test/annotation/*seg*.png` by replacing
`flair` with `seg`. Annotations are binarized at nonzero values in original
coordinates. Slices from `test/normal/` have all-zero masks. Duplicate
slice names, detected patient overlap, missing annotations and incompatible
sizes stop evaluation. Unknown patient IDs generate a warning. Verify actual
identifiers on Colab. The digest cannot detect changed image contents at
the same path. Do not mix data versions.

### Methods

- **K-Means.** All 196 patch embeddings per normal training image enter
  one global MiniBatchKMeans fit with 64 clusters. The temporary float32
  matrix uses local disk (about 294 KiB per training slice at width 384).
  There is no PCA, extra L2 normalization or background removal at fit time.
  Each patch receives its Euclidean distance to the closest centroid.
  `kmeans_centroids.npy` and `kmeans_cache.json` allow reuse for matching
  settings, split and backbone. Remove both if image contents changed.
- **JEPA.** Following [MADJEPA's random boxes](https://github.com/Sabina085/madjepa/blob/main/src/inference/generate_predictions_random_boxes.py)
  and [BraTS configuration](https://github.com/Sabina085/madjepa/blob/main/configs/inference_anomaly_detection/BraTS2021_slice.yaml),
  we average L2 prediction errors over 30 rectangles of 6 × 6 patches.
  Unlike the [original sampler](https://github.com/Sabina085/madjepa/blob/main/src/utils/inference.py),
  nine initial rectangles cover the full 14 × 14 grid, including its last
  row and column. The remaining 21 origins are sampled without replacement.
  Every validation and test slice uses the same rectangles. Context contains
  every patch outside the current rectangle. Training masks are unchanged.
- **Shared geometry.** Both methods reuse one full encoder pass per batch.
  As in [MADJEPA's map construction](https://github.com/Sabina085/madjepa/blob/main/src/evaluation/build_anomaly_maps.py),
  the patch map is resized bilinearly and placed back in the original slice.
  We apply Gaussian smoothing with sigma 4 in original pixels and exclude
  exactly black original pixels. Annotations never define the region of
  interest (ROI). Empty ROIs are reported as errors. No per-image rescaling
  is applied. Distillation and intensity baselines are outside this comparison.
  MADJEPA's BMAD scores require matching data and evaluation protocols to
  be directly comparable.

### Metric conventions

Each method has its own 99th percentile over **all normal validation ROI
pixels** after postprocessing. Only scores strictly above this threshold
are positive. The 95th, 97.5th, 99th, 99.5th and 99.9th percentiles also
give an operating-point sensitivity analysis. Tied scores can make realized
false-positive rates differ. No test threshold is used for deployment.

- Pixel AP (step integral), AUROC and segmentation counts pool all test ROI
  pixels, including normal images. Dice is `2TP / (2TP + FP + FN)` on global
  counts, not an average of slice Dice. Precision, recall and false-positive
  rate use denominators TP+FP, TP+FN and FP+TN. Undefined ratios return zero.
  Two empty masks have Dice one. False positives on a normal slice lower
  global Dice. Ranking requires both classes.
- `oracle_test_dice` is the maximum pooled Dice along the test PR curve.
  This retrospective upper bound never changes thresholds, masks or weights.
- Image AP and AUROC use each slice's maximum ROI score and its folder
  label. Pixel and image ranking metrics are independent of calibration.
- Exact pooled ranking requires RAM proportional to test foreground pixels.
  Lowering batch size controls model memory, not the final ranking arrays.
- Timing uses the first validation batch with one warmup and three measured
  repeats per method, synchronized on CUDA. It includes transfer, full
  DINOv3 extraction, method-specific computation and map restoration. Disk
  reads, image transforms, metrics and plotting are excluded. Peak CUDA
  allocation includes resident models. K-Means fit time includes embedding
  extraction and uses the original fit duration on cache hits.

### Saved results

`benchmark.csv` contains one row per method. `metrics.json`
contains the same values. `per_image_metrics.csv` records slice labels,
scores and segmentation errors. `sensitivity_analysis.csv` lists results at
each calibrated quantile. `evaluation_config.yaml` and `run.json` identify
the settings, checkpoint and split. When enabled, `anomaly_maps/` contains
one compressed NumPy file per slice with both original-size maps.

The 300 dpi figures include pixel PR and ROC, score densities, Dice against
quantile, coverage and a seeded sample alternating normal and tumor slices.
`extremes_and_errors.png` separately shows the highest and lowest tumor
Dice per method and, when present, the largest false-positive counts on
normal slices and false-negative counts on tumor slices. These are selected
examples, not an estimate of typical performance. Keep all results and
notebook outputs private. Clear notebook outputs before sharing code.
