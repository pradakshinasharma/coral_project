# Coral detector: YOLO26 on FathomNet

Detect coral colonies in deep-sea ROV images with a single-class (`coral`) YOLO26 model, trained on a dataset I built myself from [FathomNet](https://fathomnet.org/).

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pradakshinasharma/coral_project/blob/main/notebooks/coral_detector.ipynb)

This is a **baseline with a data-quality analysis**, not a production detector. The most useful finding is *why* the metrics look low (see [Key finding](#key-finding-the-labels-are-incomplete-not-just-the-model)).

## Results

| Run | Model | Params | Val P | Val R | Val mAP50 | Val mAP50-95 | Test mAP50 | Test mAP50-95 |
|---|---|---|---|---|---|---|---|---|
| **baseline** | YOLO26n | 2.5M | 0.494 | 0.338 | 0.316 | 0.196 | **0.192** | **0.108** |
| s_960 | YOLO26s | 9.5M | 0.434 | 0.315 | 0.298 | 0.173 | not run | not run |

- Both runs: 960 px input, batch 16, early stopping (patience 20), seed 42, one free Colab T4.
- Baseline stopped at epoch 79 (best epoch 59, about 45 min). `s_960` stopped at epoch 63 (best epoch 43).
- The larger model did **not** help. The difference is within the noise of a 119-image validation set, so I treat it as a tie and kept the smaller, faster model.
- The test set was evaluated **once**, on the baseline only (test P 0.313, R 0.267). I did not test `s_960`, because picking the better of two test scores would bias the result.
- Test is the honest number: validation was used to pick the best epoch and when to stop. It is also small (52 images, 101 boxes), so read it as a rough range.

![Training curves](assets/results.png)

| Validation labels | Validation predictions |
|---|---|
| ![labels](assets/val_batch0_labels.jpg) | ![predictions](assets/val_batch0_pred.jpg) |

![Precision-recall curve](assets/BoxPR_curve.png)

Recall tops out at about 0.57 even at very low confidence, so lowering the threshold cannot recover the missed corals. The model never proposes a box for them.

## Key finding: the labels are incomplete, not just the model

FathomNet annotations are not exhaustive: many visible corals simply have no box. That hurts in two ways.

- **Validation:** a correct detection on an unlabelled coral is scored as a false positive, so precision and mAP understate real performance.
- **Training:** the model is taught that some obvious corals are background, which also lowers recall.

I checked this by hand. Among the confident false positives on the validation set (confidence >= 0.5, 26 in total), I inspected a sample of 8 and **all 8 were real corals missing a label**.

I did not "fix" the validation labels with the model's own predictions. That would bias the metric in the model's favour. The reported numbers are the unmodified ones.

## Error analysis (validation set)

At confidence 0.15 and IoU >= 0.5, against 219 labelled corals:

| Found | Missed | False positives |
|---|---|---|
| 69 | 150 | 87 |

Recall by box size (fraction of the image area):

| Box size | Boxes | Recall |
|---|---|---|
| < 0.2% | 60 | 7% |
| 0.2 to 1% | 54 | 28% |
| 1 to 5% | 45 | 33% |
| > 5% | 60 | 58% |

- **Small corals are missed most.** One frame alone, a field of thin stalk-like corals, accounts for 43 of the 150 misses, so the smallest bin is skewed by it.
- **Size is not the whole story:** even the largest boxes are found only 58% of the time. That fits the label-gap explanation, plus several coral shapes (gorgonians, black corals, stony corals) merged into one class with about 350 positive training images.
- Because of this I did not push resolution (`imgsz=1280`) or run a hyperparameter search. Many source frames are only about 720 px wide, so upscaling adds little.

## Dataset

Built from the FathomNet API with [`fathomnet-py`](https://github.com/fathomnet/fathomnet-py). **The images are not included in this repo**; the notebook rebuilds the dataset.

| Step | What I did |
|---|---|
| Select images | 9 concepts: Scleractinia, Swiftia, Antipatharia, Paragorgiidae, Plexauridae, Lillipathes, Bathypathes, Alcyonacea, *Paragorgia arborea*; at most 60 images each (519 images) |
| Keep boxes | Boxes of **any** of the 50 coral concepts under Alcyonacea, Antipatharia and Scleractinia become class 0 `coral`. Using only the 9 selection concepts missed many obvious corals |
| Clean | 519 images and 981 boxes downloaded; dropped exact duplicates by `sha256`, leaving 506 images |
| Hard negatives | 120 images of anemones, sponges, sea stars and brittle stars with no coral box (empty label files) |
| Split | 70/15/15 with `GroupShuffleSplit` on the source folder in the image URL (164 groups), seed 42, so frames from the same video never land in different splits. Negatives follow their folder's split |

| Split | Images | of which negatives | Boxes |
|---|---|---|---|
| train | 455 | 110 | 624 |
| val | 119 | 8 | 219 |
| test | 52 | 2 | 101 |

Val and test contain few negatives, so they say little about false positives on rock, sponges or anemones.

**Why a folder-based split:** FathomNet records here have no usable dive ID, depth or coordinates for most images, so the folder in the URL (one video or dive) is the best available proxy. It is imperfect.

### YOLO label format

One `.txt` per image, one line per object, coordinates normalised to 0 to 1:

```
class x_center y_center width height
0 0.512 0.430 0.220 0.310
```

FathomNet gives pixel `x, y` (top-left corner), `width`, `height`, so the conversion is `x_center = (x + w/2) / img_w`, `w_norm = w / img_w` (same for y and height).

### Licence and attribution

The FathomNet image records I inspected were licensed **CC-BY-NC-ND-4.0** (non-commercial, no derivatives). Check each image's licence before reusing anything, and do not redistribute the images. Images come from several contributors (mainly MBARI and NOAA Ocean Exploration), all through FathomNet.

> Katija, K., Orenstein, E., Schlining, B. et al. *FathomNet: A global image database for enabling artificial intelligence in the ocean.* Scientific Reports 12, 15914 (2022).

## Limitations

- **Incomplete labels** (see above): reported precision, recall and mAP are conservative.
- **Small data:** 345 positive training images, 52 test images. One split, one seed, no confidence intervals. Differences of a few points are noise.
- **One merged class** for visually different corals (gorgonians, black, stony).
- **Deep-sea only.** FathomNet is mostly MBARI and NOAA deep-sea imagery, so this does not transfer to shallow reef photos.
- **Split proxy:** grouping by URL folder is not a true per-dive split.
- **Weak negative evaluation:** only 10 background images across val and test.

## Use the model

```python
from ultralytics import YOLO

model = YOLO("weights/best.pt")
results = model.predict("your_image.jpg", imgsz=960, conf=0.25)
results[0].show()
```

`weights/best.pt` is the baseline (YOLO26n, 5 MB). Ultralytics is AGPL-3.0, so check its licence before any commercial use.

## Reproduce

1. Open [`notebooks/coral_detector.ipynb`](notebooks/coral_detector.ipynb) in Colab with a T4 GPU.
2. Mount Google Drive and run the cells in order. Paths assume `Colab Notebooks/Coral_project`; change `ROOT`/`BASE` if yours differs.
3. Training from local disk (`/content/dataset`) is much faster than from Drive, which is why the dataset is copied first.

Environment: Ultralytics 8.4.224, Python 3.13, PyTorch with CUDA on a Tesla T4. Dependencies are in `requirements.txt`.

## Repo layout

```
notebooks/coral_detector.ipynb   full workflow, outputs stripped
weights/best.pt                  baseline weights (YOLO26n)
assets/                          training curves and prediction figures
requirements.txt
```

## What I would do next

1. Add the missing labels: correct the confident false positives and re-train, then compare against the original labels.
2. Use a real per-dive split once dive metadata is available.
3. Split into coral types (gorgonian, black, stony) and compare per-class recall.
4. Add more hard negatives to val and test.
