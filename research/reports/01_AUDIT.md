# Phase 1 — Research audit (2026-12-01)

Scope: dataset, splits, preprocessing, training code (`experiments/2026_water_segmentation_improvement/`), metric code,
and the production champion FPN. Re-derived where possible; earlier findings (reports/claude_handoff, 2026-10-21
audit) were re-checked, not assumed.

## 1. Splits and leakage (verified)

| Finding | Evidence |
|---|---|
| All 360 train+val tiles are 256×256 windows cut with a **128-px stride** from **one scene** (R1, 2048 × 3200 px) | `research/splits/build_spatial_splits.py`: every tile placed by exact pixel-identical 128×128 quadrants, one connected component, zero inconsistencies |
| Every original validation tile's pixels also occur in training tiles | same geometry; each val window overlaps ≥ 1 train window by 50 % |
| The 54 test tiles are one non-overlapping 6 × 9 grid from a **different region** (R2) | no shared quadrants or seams with R1; different landscape (braided river) |
| Effective independent geography: **2 scenes** | — |

Consequences:
- The original validation split cannot rank models or choose thresholds. It measures memorisation. For example, the
  original `unet_plusplus_best.pth` scored IoU 0.86 on validation but 0.12 on test.
- The test split is a single other scene. It is the only cross-scene signal available, and it was inspected during
  earlier development rounds, so it is a *diagnostic*, not a pristine benchmark.
- No geographic generalisation claim beyond "R1 → R2" is possible with this data.

**New protocol (this work):**
- Four leak-free spatial folds over R1: vertical blocks on the 128-px lattice, with a 128-px buffer.
- 24 non-overlapping metric tiles per validation block (`research/splits/r1_spatial_folds.csv`).
- Model selection, early stopping and threshold choice use **only** these validation blocks.
- R2 (test) is evaluated once per final model.

## 2. Data properties (re-verified 2026-10-21; dataset files unchanged)

**Basic properties:**
- 414 pairs, all 256×256 RGB uint8 PNG.
- Masks are strictly {0, 255}.
- No corrupt or unpaired files, and no exact or near duplicates as whole tiles. The overlap is partial (50 %), which
  is why tile-level duplicate checks missed it.

**Water fraction:**

| | R1 (train+val) | R2 (test) |
|---|---|---|
| Water fraction | ~4 % | 13.4 % |
| Empty masks | 34 | 0 |

**Radiometry:**
- The images are very dark 8-bit exports: 99 % of pixels are ≤ 40/255.
- R1 uses 85–113 grey levels per channel; R2 only 32–55. This is a radiometric domain shift between the scenes.
- The original reflectance scaling is undocumented.

**Labels:**
- In most tiles, the pixels labelled water are *brighter* than the land around them: 210/273 R1 tiles and 52/53 R2 tiles.
- R2 masks cover whole braided-river corridors, including bright gravel/bar surfaces. R1 masks trace thin stream lines
  along valleys that are often not visible in RGB.
- So the labels probably represent mapped channel extent rather than water visible on the image date. This is
  supported by the evidence but not proven, because label provenance is unknown.
- This caps the IoU any RGB model can reach against these labels.

## 3. Training code (EXP06 champion recipe)

**Recipe:** FPN-ResNet34 (ImageNet), Focal Tversky (α 0.3, β 0.7, γ 1.333), AdamW lr 4e-4, weight decay 1e-4,
cosine schedule, batch 8, 14 epochs, water-tile-balanced sampling.

**Augmentation:** D4 flips/rotations; brightness, contrast, gamma and saturation jitter on the image only.
Geometric transforms use nearest-neighbour interpolation for masks, which is correct.

**Preprocessing:** RGB/255 with no normalisation, identical in training and serving (verified).

**Defects:**
- The best checkpoint and τ were selected on the leaked validation split (above).
- Seeds were set, but there are no logs of the selection procedure beyond JSON summaries.

## 4. Metric implementations

- `research/train.py::metrics` was checked against a hand-computed confusion matrix:
  - TP = 2, FP = 1, FN = 1, TN = 4;
  - IoU 0.5, Dice 0.667, P = R = 0.667;
  - accuracy 0.75, background IoU 0.667.

  All match. Undefined per-tile values are excluded and counted, never smoothed.
- `src/evaluate.calculate_metrics` is correct for non-empty masks. Its 1e-6 smoothing scores empty-mask /
  empty-prediction tiles as Dice = IoU = 1, inflating macro scores on splits with empty tiles; R1 has 34. Not used
  for any number in this work.
- `scripts/verify_serving_runtime.py` and `research/train.py` agree on the champion's R2 confusion counts:
  256,886 / 81,954 / 216,760 / 2,983,344.

## 5. Why the champion FPN has low recall (R2 test, τ = 0.5)

**Recall is 0.542: 216,760 of 473,646 water pixels are missed.** From earlier per-component analysis on R2:
- 0 of 37 components under 50 px were detected;
- 1 of 53 components of 50–499 px was detected.

The thin dendritic channels and the bright braided-bar surfaces of the R2 labels are the main source of misses.

**Likely contributors, ranked:**
1. **Label/semantic shift.** Bright channel corridors in R2 look unlike R1's water.
2. **Radiometric shift.** R2 is coarser and brighter.
3. **Thin structures at 10 m.** Many are only 1–3 px wide.
4. **Leaked model selection.** The checkpoint was chosen for R1 memorisation.

Items 2–4 are addressable by training choices; item 1 is not, without relabelling or more data.
