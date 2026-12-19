# Brain MRI anomaly localization roadmap

## Scientific question

On BMAD and MedIAnomaly BraTS2021 slices, does contextual prediction improve tumor
localization over global K-Means on the same frozen DINOv3 features?
Primary endpoints are pooled pixel AUROC and image AUROC using slice maxima.
Secondary endpoints are pixel and image average precision. Track resource use.
A slice without a visible lesion does not establish a healthy patient.

P0 establishes the measurement protocol. P1 isolates data, scoring and
training effects. P2 changes the model or adaptation strategy. A checked
item means implemented and tested on synthetic inputs. Real cohort runs
have separate entries. Record run IDs, seeds and conclusions here as new
evidence becomes available.

## P0 · Inference at a fixed checkpoint

- [x] INF-01 · Sample variable rectangles with one shared draw for area and aspect ratio.
- [x] INF-02 · Build the sampled context before subtracting each target.
- [x] INF-03 · Include black background by default. Allow an explicit exclusion study.
- [x] INF-04 · Replay seeds 0–29 across images, record coverage and leave unobserved patch scores at zero.
- [x] INF-05 · Average L2 errors, resize twice, restore borders, smooth and scale globally per method. Report pixel and image AP/AUROC.
- [x] INF-06 · Save continuous scores, geometry and truth. Support CPU replay from saved maps.
- [x] INF-07 · Check sampling, contexts, coverage, error aggregation, scaling and batch equivalence.
- [ ] RUN-01 · Evaluate the original best checkpoint on Colab. Check file pairing, split digest, model revision, coverage and memory.
- [ ] RUN-02 · Compare against previously measured results at the same checkpoint and split. Treat this as a combined protocol effect. Do not attribute a joint change to any individual step.

## P0 · Continuous evaluation and next ablation

- [x] EVAL-01 · Remove calibration passes and threshold-based analysis from evaluation.
- [x] EVAL-02 · Report pixel and image AUROC, AP, timing and GPU memory.
- [x] EVAL-03 · Keep ROC, precision-recall, score distributions and mask coverage.
- [x] EVAL-04 · Sample four-column comparisons on CPU from existing and new runs.
- [x] EVAL-05 · Save both raw patch grids before interpolation and smoothing.
- [x] EVAL-06 · Map mean, population standard deviation and maximum frequency by patch for both methods. Exclude unobserved JEPA positions.
- [x] EVAL-07 · Rebuild paired maps on CPU with configurable border suppression before interpolation and compare AUROC and AP at both levels.
- [ ] EXP-05 · Measure spatial bias on the bottom and right ViT borders. Compare width 0 with width 1 on the bottom and right, then on all sides. Keep the same checkpoint, test slices, masks, ROI and smoothing. Check JEPA coverage and inspect lesions near the edges.

## P1 · Measurement and data

- [ ] EXP-01 · Include versus exclude exact black pixels. Keep predictions and smoothing fixed.
- [ ] EXP-02 · Measure the effect of spatial coverage at fixed mask count and compute budget. Report coverage by location and errors near borders.
- [ ] EXP-03 · Compare global and spatially dependent thresholds estimated only from normal validation images. Match validation false-positive rates.
- [x] DATA-01 · Select BMAD or MedIAnomaly through `data.dataset`. Preserve the BMAD splits, use only good slices for fitting and checkpoint selection, and report patient overlap. Check both layouts on synthetic files.
- [ ] DATA-01a · Compare both benchmarks on real data with the same model settings. Record counts and patient overlap for each official split. Report differences in preparation, modalities and patient populations separately.
- [ ] DATA-02 · Vary the number of lesion-free training slices using nested patient subsets, a fixed validation/test split and a matched update budget.

## P1 · Training

- [x] TRAIN-01 · Include the last valid context and target origins in the training collator. Preserve the original inference masks and row-major truncation.
- [ ] RUN-04 · Retrain the new baseline in a fresh folder with TRAIN-01 enabled. Compare with the original bounds on the same split, seed and hyperparameters. Keep border suppression at zero for both runs.
- [ ] TRAIN-02 · Remove row-major context truncation bias while holding visible-token counts fixed.
- [ ] TRAIN-03 · Compare compatible pretrained I-JEPA predictor initialization with random initialization. Document any unmatched weights.
- [ ] TRAIN-04 · Study learning rate, warmup, weight decay, batch size and training length one at a time. Select settings on validation only.

## P2 · Architecture and adaptation

- [ ] ARCH-01 · Compare predictor depths of 2, 4, 8 and 16 blocks at fixed width and training budget.
- [ ] ARCH-02 · Unfreeze the patch projection alone.
- [ ] ARCH-03 · Unfreeze progressively more final Transformer blocks.
- [ ] ARCH-04 · Fine-tune the full backbone.
- [ ] ARCH-05 · Compare LoRA with partial fine-tuning at comparable trainable parameter counts.
- [ ] ARCH-06 · Introduce an EMA target encoder for applicable trainable-backbone experiments. Compare with a fixed target under the same context adaptation.
- [ ] EXP-04 · Evaluate a k-NN feature baseline with FAISS using the same training patches and evaluation protocol.

## Cross-experiment controls

- [ ] COST-01 · For each run, report quality, fitting/training duration, inference latency and throughput, peak GPU memory and trainable parameters on identical hardware.
- [ ] RUN-03 · Repeat selected comparisons with paired seeds and report variability. Record checkpoint, commit, configuration, split digest and hardware for every run.

Keep a fixed reference run for each stage. Change one factor per comparison
and identify unavoidable confounders. Compare models on the same slices with
the same transformations and postprocessing. Keep the test set out of model
selection.

| Run ID | Reference | Change | Evidence | Conclusion |
| --- | --- | --- | --- | --- |
| RUN-01 | Fixed training checkpoint | Inference protocol | Pending Colab | Pending |
