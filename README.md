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
Real MRI training and evaluation remain unverified. See the [experiment roadmap](ROADMAP.md).

## Train on Colab

Open [intensity_benchmark.ipynb](notebooks/intensity_benchmark.ipynb) once this revision is available
on GitHub. Use Python 3.11+ and a CUDA runtime. Accept the DINOv3 model
license, store a read token as `HF_TOKEN` in Colab Secrets and allow the
notebook to access it. Keep outputs private and clear them before sharing.
The notebook mounts Drive and extracts BMAD to local runtime storage.
For saved checkpoints run steps 1 through 5, then 7 and 8. Step 6 trains
or resumes the four augmented variants if needed.

For a single training run in Python use the following.

```python
from src.config import load_config
from src.training.train import train

config = load_config("configs/default.yaml")
results = train(
    config=config,
    data_dir="/content/BraTS2021_slice",
    output_dir="/content/drive/MyDrive/project_MADJEPA/bmad/experiment_02",
    resume_from=None,
)
```

Use a new output directory for each run. After a disconnect, restore the
same local files and rerun the notebook with the same series. In Python use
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
are regenerated from checkpoint history. The standalone training benchmark includes data loading and forward and
backward passes without optimizer updates.

## Training intensity experiments

The notebook reads the two-layer unaugmented reference from
`/content/drive/MyDrive/project_MADJEPA/bmad/experiment_correction_blocs/best_checkpoint.pt`.
It never trains or overwrites that reference. The checkpoint contains the
model configuration, so a separate YAML file is optional. When present it
must match the checkpoint. Older snapshots default to no augmentation.
[default.yaml](configs/default.yaml) defines the sampling ranges.

| Preset | Operations in order | Folder under `project_MADJEPA/bmad/` |
| --- | --- | --- |
| baseline | None | `experiment_correction_blocs` |
| EXP-01 | Brightness | `intensity/EXP-01` |
| EXP-02 | Contrast | `intensity/EXP-02` |
| EXP-03 | Gamma | `intensity/EXP-03` |
| EXP-04 | Brightness, contrast, gamma | `intensity/EXP-04` |

After the random crop and ToTensor, each training slice receives independent
uniform draws shared across channels. Brightness multiplies by a factor in
[0.85, 1.15]. Contrast scales deviations from the current non-black pixel
mean by a factor in [0.85, 1.15]. Gamma raises intensities to a power in
[0.8, 1.2]. Each step preserves black background and clips to [0, 1].
ImageNet normalization follows. Both JEPA passes use this same tensor.

Keep the baseline seed, split, masking, optimizer and model settings for all
runs. Resume uses the saved configuration, including sampling ranges.
Step 7 loads DINOv3 once and processes the official BMAD test split once.
The notebook extracts full and masked embeddings in batches of eight images
with up to two compatible masks per forward pass. It checks free local disk
space before extraction. With the default masks and backbone, FP32 embeddings
occupy 6.32 MiB per slice. Allow another six bytes per original pixel for
the ROI, ground truth and one head's scores, plus file overhead.

DINOv3 is released before a single predictor loads each set of weights once
and replays the cached batches. Timings separate extraction, prediction
with map restoration, and AUROC. The local cache is temporary and is removed
when step 7 exits. The evaluator checks the training split,
preprocessing, architecture, masks and intensity presets before sharing inputs.
Temporary files hold only one head's raw scores. Pixel AUROC uses exact pair counts with half credit
for tied scores, processing negative pixels in blocks. This trades disk
I/O and speed for lower RAM and GPU memory use.
Pixel AUROC pools ROI pixels and image AUROC uses each
slice's maximum. Step 8 writes both AUROCs and their differences from the
reference in percentage points to `intensity/comparison.csv`. Validation
curves are included when training logs are available. The separate Python
API below still supports a full comparison with K-Means.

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

Set `data.dataset` in [configs/default.yaml](configs/default.yaml). New
experiments default to `bmad`. Configurations and checkpoints without
this field are interpreted as `medianomaly`. Use a separate experiment
directory for each benchmark. Data and model settings must match on resume.

| Dataset | Local root | Training | Healthy validation for checkpoint selection |
| --- | --- | --- | --- |
| `bmad` | `/content/BraTS2021_slice` | `train/good/` | `valid/good/img/` |
| `medianomaly` | `/content/BraTS2021` | Normal subset of `train/` | Held-out normal subset of `train/` |

BMAD uses the official splits regardless of `validation_ratio`. Both
`valid/` and `test/` contain `good/` and `Ungood/` (capital U), each with
`img/` and `label/`. The validation loader counts `Ungood` files but never
feeds them to the model. During evaluation, both test classes are paired
with same-named masks. The folder determines the class. In `00002_60.png`,
`00002` identifies the patient. The loader reports slice and distinct
patient counts per split and class. At test loading it warns about patients
shared with either validation class without changing split membership.

For [MedIAnomaly](https://zenodo.org/records/12677223), keep the original
folder layout and patient grouping.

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
The new baseline uses `mask.include_last_position: true` for training and
validation. Each origin ranges from zero through grid size minus block size,
inclusive. All 196 patches can become targets and the initial 13 × 13 context
can occupy any of the four corners. Sampling frequencies still vary by position.
Set the flag to `false` to reproduce the original exclusive bounds. Older
snapshots without the flag keep those bounds. Inference masks are unchanged.
Use a fresh experiment folder for retraining.
Target blocks can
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
transform = make_transforms(train=False, **cfg.data.transform_kwargs())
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

**Primary endpoints are pixel AUROC and image AUROC.** Does predicting
a patch from its context localize tumors better than measuring its distance
to normal embedding clusters? A high error is an anomaly hypothesis, not a
clinical diagnosis. A patient with a tumor can have slices without visible
lesions.

Call the evaluation function directly for the two-method report.
Fresh inference requires the repository revision with the evaluation code, access
to the same Hugging Face model, the extracted local data and the experiment's
`config.yaml` and `best_checkpoint.pt`. No training session is required.
For a local Python environment install `pip install -r requirements.txt`.

```python
from src.evaluation.evaluate import evaluate

results = evaluate(
    experiment_dir="/content/drive/MyDrive/project_MADJEPA/bmad/experiment_02",
    data_dir="/content/BraTS2021_slice",
    checkpoint="best_checkpoint.pt",
    output_dir="/content/drive/MyDrive/project_MADJEPA/bmad/experiment_02/evaluation_madjepa",
)
print(results)
```

The checkpoint must have been chosen using training validation loss.
Saved training snapshots use the same training settings. The notebook reads
inference settings from [configs/default.yaml](configs/default.yaml) and passes
them as `settings=load_config().evaluation` without modifying the experiment.
Use a fresh output directory for each protocol. Never select settings
based on test scores. If CUDA memory is limited, reduce
`evaluation.jepa.masks_per_batch` or `evaluation.batch_size`.

### Data and leakage controls

The original training loaders reconstruct the split and its filename/order
digest is compared with the checkpoint **before fitting**. The baseline
uses only the normal training subset. A single validation batch is used
for timing. No calibration distributions or segmentation thresholds are
computed.

The [MedIAnomaly loader](https://github.com/caiyu6666/MedIAnomaly/blob/main/reconstruction/dataloaders/dataload.py)
pairs `test/tumor/*flair*.png` with `test/annotation/*seg*.png` by replacing
`flair` with `seg`. Annotations are binarized at nonzero values in original
coordinates. Slices from `test/normal/` have all-zero masks. Duplicate
slice names, missing annotations and incompatible sizes stop evaluation.
Detected patient overlap with the training pool stops MedIAnomaly evaluation.
BMAD retains its official validation and test cohorts and reports overlap.
Unknown patient IDs generate a warning. Verify actual
identifiers on Colab. The digest cannot detect changed image contents at
the same path. Do not mix data versions.

### Methods

- **K-Means.** All 196 patch embeddings per normal training image enter
  one global MiniBatchKMeans fit with 64 clusters. The temporary float32
  matrix uses local disk (about 294 KiB per training slice at width 384).
  There is no PCA, extra L2 normalization or background removal at fit time.
  Each patch receives its Euclidean distance to the closest centroid.
  `kmeans_centroids.npy` and `kmeans_cache.json` allow reuse for matching
  settings, split and backbone. Use a new folder if image contents changed.
- **JEPA.** Inference follows [MADJEPA 61fa996](https://github.com/Sabina085/madjepa/blob/61fa996e87d9029cde242ae0835c52ce7446498f/src/inference/generate_predictions_random_boxes.py).
  The same 30 seeds (0 through 29) apply to the benchmark batch and every test image.
  A single Torch draw determines area and aspect ratio using the checkpoint's
  training ranges. Python samples patch-aligned origins with inclusive final
  positions. The [context sampler](https://github.com/Sabina085/madjepa/blob/61fa996e87d9029cde242ae0835c52ce7446498f/src/utils/inference.py)
  restarts at attempt one for each target, using Torch sizes and NumPy
  RandomState positions with exclusive upper bounds. The default initial
  context is the top-left 13 × 13 region. Subtract the target before attention.
  Invalid configurations stop after the configured attempt limit.
  Only pairs with equal target and context lengths share a forward pass.
- **Coverage.** With the default 14 × 14 grid, the reference draws yield
  997 patch predictions across 186 distinct patches. Average L2 errors
  per patch. The 10 uncovered patches start at zero. Interpolation and
  smoothing can spread neighboring scores into those locations.
- **Shared geometry.** Both methods reuse one full encoder pass. Following
  [MADJEPA map construction](https://github.com/Sabina085/madjepa/blob/61fa996e87d9029cde242ae0835c52ce7446498f/src/utils/anomaly_maps.py),
  bilinear interpolation first reaches the model input size (224 × 224),
  then the original crop size. Restore zero borders and apply Gaussian
  smoothing at sigma 4 in original pixels. We use PyTorch with
  `align_corners=False` and exclusive Pillow crop bounds. MADJEPA uses
  OpenCV and inclusive coordinates. Small numerical differences are possible.
  The ROI includes the entire image by default. Set
  `evaluation.postprocessing.exclude_background: true` to exclude original
  black pixels. Never use annotations to define the ROI.
- **Scale.** For continuous metrics each method uses its own test-wide
  `(score - min) / (max - min + 1e-8)` over all ROI pixels. A constant
  distribution maps to zero. Only test slices contribute to the extrema in
  `normalization.json`. Training and validation scores are excluded.
  Metrics and heatmaps use the same extrema, leaving the saved maps raw.

### Metrics and benchmarks

- Pixel AUROC pools all test ROI pixels, including normal slices. Image
  AUROC uses each slice's maximum ROI score and its image label. Both
  levels require positive and negative examples.
- Pixel AP and image AP are secondary endpoints. AP uses the step integral
  of precision over recall. All four metrics use the continuous normalized
  scores. Only the plotted curves are thinned.
- Each standalone benchmark uses the first validation batch with one warmup
  and three timed passes, CUDA synchronization and peak allocated GPU MiB
  when available. Timings include the encoder, transfer and map restoration.
  The combined test pass shares the full encoder between methods.

### Saved results

`metrics.json` and `benchmark.csv` compare both methods, including K-Means
fit time, latency and throughput. `per_image_metrics.csv` stores raw maxima.
The figures include pixel ROC, precision-recall, class score distributions,
JEPA coverage and a reproducible four-column sample.
Keep `evaluation_config.yaml`, `run.json`, `timing.json`, `coverage.npy`,
`normalization.json` and `scores_manifest.json` with `anomaly_maps/*.npz`.
The manifest records slice IDs, dimensions, labels and crop coordinates.
Each archive stores the original MRI, annotation, ROI and both raw
postprocessed maps. Keep the files private and clear notebook outputs
before sharing.

New archives also contain `grid_K-Means` and `grid_JEPA` before interpolation
and smoothing (14 × 14 by default). Read them with
`SavedScores(output_dir)[i].grids` from `src.evaluation.scores`.
Older archives return an empty grid dictionary. Smoothed maps cannot
recover the original grids exactly. The grids always retain the original
aggregated scores, even when border suppression is enabled.

### Border ablation on CPU

In `evaluation.postprocessing`, `zero_border_patches: 0` preserves the
original protocol. A width of 1 zeros the outermost patch layer after
aggregation and before both interpolation steps and Gaussian smoothing.
`border_mode: all` applies to all four sides. `bottom_right` applies only
to the final rows and columns. The width must leave at least one patch.
The evaluation ROI and ground truth stay fixed, including lesions at the
edges. Smoothing may spread nonzero scores back into the border.

For existing grid exports, set `output_dir` to the evaluation folder.
The comparison works even if the original run used border suppression.

```python
from src.evaluation.borders import compare_borders

rows, figure = compare_borders(output_dir, zero_border_patches=1, border_mode="bottom_right")
display(figure)
```

Both variants are reconstructed from the same raw grids and saved crop
coordinates. Before always uses width 0. Each method and variant uses its
own global test extrema for AUROC and AP. The paired heatmaps share a
color scale within each method. Change `n` or `seed` to select other examples.
The comparison reads each archive once and uses temporary local disk
(17 bytes per ROI pixel) for four score vectors and the truth. It returns
the table and figure in memory and leaves the evaluation directory untouched.

### Patch statistics

Reports save six maps in `patch_statistics.npz` and `figures/patch_statistics.png`.

Each test slice contributes once, including normal and tumor slices. The
input is the raw JEPA prediction error or K-Means distance at each grid
location, before interpolation, smoothing and min-max normalization.
For each method, `mean` and `std` describe the mean and population standard
deviation across slices. `argmax_frequency` is the fraction of slices whose
maximum occurs at that location. Ties split one vote equally. The plot
shows percentages. Uncovered JEPA positions are excluded and shown in
gray (NaN). K-Means uses every patch.

For example, `stats["JEPA_argmax_frequency"]` contains the
frequency grid. The maximum of a raw grid can move after smoothing, so
these maps describe patch behavior before the image AUROC scoring step.

### CPU exploration and replay

For the saved comparison, run steps 1, 5 (settings only) and 8.
Use the following snippet to sample slices from one evaluation folder.
Only the requested slice files are opened. Each method uses a fixed
test-wide heatmap scale.

```python
from src.evaluation.visualization import random_slices

display(random_slices(output_dir, n=5, seed=None))
```

To rebuild a missing two-method report after inference, call
`evaluate_saved(output_dir, output_dir / "cpu_replay")` on the saved maps.
