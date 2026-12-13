# lesion-occlusion

Does a mammography classifier still predict malignancy when the lesion is hidden?

This repository trains benign-versus-malignant classifiers on full CBIS-DDSM mass
mammograms, then re-scores the held-out test set with the lesion removed, blurred,
inpainted or isolated. Each condition is compared with the unaltered images using
patient-level bootstrap confidence intervals, and Grad-CAM is recorded for every
condition so heatmaps can be checked against what the model actually needs.

## Conditions

| Name | What changes |
|---|---|
| `full` | Nothing |
| `blackout_m{0,10,25}` | Lesion set to zero, with the mask widened by 0, 10 or 25 pixels |
| `meanfill_m*` | Lesion set to the median intensity of the surrounding breast |
| `blur_m*` | Lesion replaced by a heavily blurred copy |
| `inpaint_m*` | Lesion filled from the surrounding tissue (Telea inpainting) |
| `random_blackout_m*`, `random_inpaint_m*` | A region of the same shape elsewhere in the breast, averaged over several draws |
| `lesion_only_m{0,25}` | Everything outside the lesion set to zero |
| `breast_only` | Everything outside the breast set to zero |
| `{blackout,inpaint}_m{0,25}+hotspot` | After that occlusion, the Grad-CAM hotspot of the occluded image (same area as the removed region) is removed too |
| `{blackout,inpaint}_m{0,25}+random` | The same, with a region of the hotspot's shape placed at random in the breast instead |

Margins are in pixels at the cached resolution of 1024 × 512.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## Data

The Kaggle JPEG release of CBIS-DDSM
([awsaf49/cbis-ddsm-breast-cancer-image-dataset](https://www.kaggle.com/datasets/awsaf49/cbis-ddsm-breast-cancer-image-dataset))
is used. Only mass cases are kept. An image is malignant if any of its masses is,
and its lesion mask is the union of its mass masks. The official test set is held
out; the official training set is split into training and validation by patient,
and patients who also appear in the test set are dropped from training.

```bash
lo-preprocess --root path/to/cbis-ddsm --out cache
```

## Training

Training runs on a GPU, either with `notebooks/train_kaggle.ipynb` on Kaggle or locally:

```bash
lo-train --cache cache --out runs --architecture resnet50 --seed 0
```

Supported architectures are `resnet50` and `efficientnet_b0`, both initialised from
ImageNet weights.

## Test performance

```bash
lo-evaluate --cache cache --checkpoints runs/*.pt --out results
```

For each checkpoint this writes the test logit for every image, and a table with
test AUROC overall and by view, each with a 95% patient-level bootstrap confidence
interval, next to the validation AUROC used to choose the checkpoint.

## Occlusion experiment

```bash
lo-occlude --cache cache --checkpoints runs/*.pt --out results
```

Grad-CAM always explains the malignant output. For each checkpoint this writes
per-image predictions and three tables:

- `*_summary.csv`: AUROC per condition with its 95% confidence interval, the paired
  difference from `full`, and Grad-CAM measures within the breast: the share of the
  map on the lesion, the ratio of that share to the lesion's share of the breast
  (1 is chance), the same ratio for a 25-pixel ring, and how often the map's peak
  falls on the lesion.
- `*_confirmed_summary.csv`: the same AUROC analysis on the images whose Grad-CAM
  peak lies on the lesion in the unaltered image.
- `*_hotspot_summary.csv`: paired AUROC differences between removing the Grad-CAM
  hotspot and removing a random region, after each occlusion.

On a GPU-less machine this is slow; `notebooks/occlude_kaggle.ipynb` runs it on Kaggle.

Breast masks in an existing cache can be rebuilt without touching the images:

```bash
lo-preprocess --tissue-only --out cache
```

## License

MIT
