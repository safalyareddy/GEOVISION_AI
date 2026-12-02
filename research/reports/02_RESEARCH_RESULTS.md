# Research results — segmentation optimisation on leak-free spatial validation (2026-12-01 → 12-02)

**Bottom line.** No architecture, loss, augmentation or learning-rate change beat the existing FPN-ResNet34 /
Focal Tversky recipe **consistently across spatial folds**. The production model was therefore kept unchanged.
The binding constraint is the data, not the model:
- the training set is one scene of 360 overlapping windows (≈100 unique tile-areas);
- the test set is one other scene;
- the labels likely mark channel extent rather than visible water.

## 1. Protocol

**Folds.** Four vertical blocks of scene R1, with a 128 px buffer between training and validation. 24
non-overlapping validation tiles per block. Screening used folds 3 and 0.

**Training.** Model selection by validation IoU at τ 0.5, early stopping with patience 8, and a threshold sweep
from 0.20 to 0.80 on validation only.

**Metrics.** Water class; *micro* = pooled pixels. "Mean ± std" is over the two folds (sample std).

**Noise floor.** E09 repeats E00 with only the seed changed. That alone moves fold-0 IoU by **0.035** and the
two-fold mean by 0.018. **Differences under about 0.035 are not evidence of improvement.**

**Scene R2.** Not used in any of this; only the locked production model was evaluated on it.

## 2. Results (validation, folds 3 / 0, τ = 0.5)

| ID | Change vs E00 | IoU mean ± std | IoU fold 3 / 0 | Δ IoU vs E00 (fold 3 / 0) | Dice | Precision | Recall | Pixel acc. | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| **E00** | baseline: FPN-R34, Focal Tversky α0.3 β0.7 γ1.333, lr 4e-4, D4 + photometric jitter | **0.505 ± 0.076** | 0.558 / 0.451 | — | 0.669 | 0.711 | 0.632 | 0.974 | reference |
| E09 | seed 7 (noise control) | 0.487 ± 0.100 | 0.558 / 0.416 | −0.001 / −0.035 | 0.652 | 0.704 | 0.616 | 0.971 | seed noise ≈ 0.035 |
| E14 | UNet++ R34 | 0.510 ± 0.094 | 0.576 / 0.444 | +0.018 / −0.008 | 0.673 | 0.725 | 0.629 | 0.975 | within noise, mixed sign |
| E13 | UNet R34 | 0.501 ± 0.087 | 0.562 / 0.439 | +0.004 / −0.012 | 0.665 | 0.673 | 0.658 | 0.972 | within noise |
| E15 | DeepLabV3+ R34 | 0.440 ± 0.006 | 0.444 / 0.436 | −0.114 / −0.015 | 0.611 | 0.698 | 0.544 | 0.971 | worse in both folds |
| E08 | scale-crop augmentation | 0.493 ± 0.089 | 0.555 / 0.430 | −0.003 / −0.021 | 0.658 | 0.705 | 0.616 | 0.973 | no gain |
| E05 | class-weighted BCE (pos_weight 4) | 0.490 ± 0.073 | 0.542 / 0.438 | −0.017 / −0.013 | 0.656 | 0.695 | 0.622 | 0.973 | no gain |
| E12 | lr 8e-4 | 0.489 ± 0.102 | 0.561 / 0.417 | +0.002 / −0.035 | 0.653 | 0.693 | 0.620 | 0.973 | no gain |
| E10 | Focal Tversky α0.2 β0.8 | 0.470 ± 0.011 | 0.478 / 0.463 | −0.081 / +0.012 | 0.640 | 0.709 | 0.584 | 0.973 | worse |
| E01 | BCE + Dice | 0.469 ± 0.089 | 0.531 / 0.406 | −0.027 / −0.045 | 0.636 | 0.723 | 0.580 | 0.973 | worse |
| E06 | per-image normalisation | 0.459 ± 0.035 | 0.484 / 0.434 | −0.075 / −0.018 | 0.628 | 0.676 | 0.591 | 0.971 | worse |
| E11 | lr 2e-4 | 0.451 ± 0.030 | 0.472 / 0.430 | −0.086 / −0.021 | 0.622 | 0.696 | 0.564 | 0.971 | worse |
| E03 | Dice only | 0.450 ± 0.060 | 0.493 / 0.408 | −0.066 / −0.044 | 0.620 | 0.762 | 0.525 | 0.973 | worse (recall ↓) |
| E04 | Tversky (no focal) | 0.436 ± 0.020 | 0.451 / 0.422 | −0.108 / −0.029 | 0.608 | 0.799 | 0.496 | 0.973 | worse (recall ↓) |
| E02 | BCE + Lovász | 0.421 ± 0.032 | 0.398 / 0.443 | −0.161 / −0.008 | 0.592 | 0.804 | 0.469 | 0.973 | worse (recall ↓) |
| E07 | strong radiometric aug + re-quantisation | 0.240 ± 0.179 | 0.113 / 0.366 | −0.445 / −0.085 | 0.370 | 0.407 | 0.344 | 0.950 | **failed** |
| E16 | FPN with 2× internal input upsampling | — | — | — | — | — | — | — | **in progress, no result yet** (see §2a) |
| E17 | Focal Tversky + boundary-weighted BCE | — | — | — | — | — | — | — | **in progress, no result yet** (see §2a) |

The full per-fold values, best thresholds, epochs and training times are in `research/experiments/results_per_fold.csv`
and `results_aggregate.json`.

**Fold-optimal thresholds vary from 0.2 to 0.8**, even for the same recipe. A single "validated" alternative to
τ 0.5 is therefore not supported, and the production threshold stays at 0.5.

### 2a. Experiments still running at the time of writing (2026-12-02, about 13:30 IST)

`research/chain_round3_4.sh` (detached, kept awake with `caffeinate`) runs, in order:
1. E16 on folds 3 and 0 (E16 fold 3 was training at commit time);
2. E17 on folds 3 and 0;
3. a four-fold extension: E00, E14 and E13 on folds 1 and 2.

No E16, E17 or fold-1/2 result is included in this report.
- **When they finish:** `python research/summarize.py --folds 3,0` (or `--folds 0,1,2,3`) appends them.
- **Re-assessment criterion:** a change counts as an improvement only if it is better in *every* fold by more
  than the seed noise (about 0.035), without a large precision or recall regression.
- **Stopped run:** one separate E17 fold-3 run was started and deliberately stopped by me, to avoid duplicating
  the chain's run. It produced no result and no registry entry.
- **E16 cost:** E16 has about 4× the per-tile compute of E00. Any thin-water gain must be weighed against
  production latency (estimated FPN 40 ms → about 160 ms per tile; not measured).

## 3. Thin-water, size and boundary analysis (validation folds 3 + 0 pooled, τ 0.5)

**Definitions (fixed before the comparison):**
- **Size bins:** 8-connected ground-truth components: tiny < 50 px, small 50–499, medium 500–4,999, large ≥ 5,000.
- **Boundary IoU:** Cheng et al. 2021, d = 2 px.
- **Edge recall:** GT pixels within 1 px of the contour.
- **Interior:** GT eroded by 2 px.

| Model | IoU | Boundary IoU | Edge recall | Interior recall | Interior precision | Components detected (tiny / small / medium / large) |
|---|---|---|---|---|---|---|
| E00 FPN | 0.498 | 0.116 | 0.339 | 0.771 | 0.759 | 1/24 · 4/31 · 11/27 · 3/5 |
| E09 FPN seed 7 | 0.471 | 0.112 | 0.322 | 0.761 | 0.700 | 1/24 · 4/31 · 9/27 · 3/5 |
| E13 UNet | 0.493 | 0.138 | 0.389 | 0.782 | 0.705 | 1/24 · 3/31 · 15/27 · 3/5 |
| E14 UNet++ | 0.502 | 0.145 | 0.352 | 0.753 | 0.774 | 1/24 · 5/31 · 11/27 · 3/5 |
| E15 DeepLabV3+ | 0.440 | 0.087 | 0.264 | 0.688 | 0.746 | 0/24 · 5/31 · 4/27 · 3/5 |
| **Production FPN, R2 (locked τ 0.5)** | **0.462** | 0.108 | 0.317 | 0.616 | 0.806 | 1/37 · 4/53 · 20/43 · 14/22 |

The table's IoU pools both folds' pixels, so E00 reads 0.498 here and 0.505 as the per-fold mean in §2. This is
the same data under a different averaging; see §6.

**Findings:**
- **Full-resolution decoders give sharper boundaries but not better overlap.** UNet and UNet++ improve boundary
  IoU by +0.02 to +0.03, more than the seed effect on that metric (0.004), but overall IoU is unchanged. FPN
  predicts at 1/4 resolution, which explains the softer boundaries.
- **Tiny water is essentially undetectable at 10 m.** 1 of 24 components under 50 px were found on validation and
  1 of 37 on R2, for every model.
- **Edge pixels are the main recall loss.** Edge recall is 0.32–0.39, against 0.62–0.78 for interior pixels.
- **Error sources (R2):**
  - 67 % of false-positive pixels are brighter than the land's 75th percentile (bright land);
  - 22 % of false negatives are dim water (validation: 37–41 %).
- **Morphological post-processing was tested and rejected.** Opening and small-component removal changed IoU by
  +0.0004; closing lowered it.

## 4. Why the stretch targets (IoU 0.70–0.90) were not reached

- **Labels.** In 210/273 R1 tiles and 52/53 R2 tiles, the pixels labelled water are brighter than the surrounding
  land. R2 masks cover whole braided-channel corridors, including bright bars, and R1 masks trace streams that are
  often not visible in RGB. An RGB model cannot recover such labels pixel-exactly. This is supported by the
  evidence but not proven, because label provenance is unknown.
- **Data volume and diversity.** About 100 unique tile-areas from one training scene, and a test set from one other
  scene. Validation variance across folds (std ≈ 0.08) exceeds every intervention effect.
- **Resolution.** 1–3 px streams at 10 m cannot be resolved reliably in RGB at 256×256.

These are data limits, so more loss or architecture tuning on this dataset is unlikely to move IoU materially.

## 5. Recommended next direction (priority order)

1. **More independent scenes.** 20–50 independent Sentinel-2 scenes from multiple regions and seasons, with a
   geographically held-out test set, e.g. starting from the Earth Surface Water Dataset (95 scenes; licence to be
   confirmed).
2. **Re-labelled visible-water masks.** Masks for water visible on the image date, drawn with MNDWI assistance,
   with double-annotated QC.
3. **Multispectral input.** B08 near-infrared and B11 shortwave-infrared bands. Water absorbs strongly there,
   which addresses dim-water misses and bright-land false positives.
4. **Only then:** full-resolution decoders (UNet/UNet++ showed a boundary advantage), and E16-style higher
   resolution for thin channels.

## 6. Reconciled numbers

| Apparent inconsistency | Explanation |
|---|---|
| E00 fold 3: 0.5242 in the training log vs 0.5583 in the summary | The log's last line is the *final* epoch (27); 0.5583 is the *selected best* epoch (19) |
| E00 "0.558" in the post-processing analysis | Same selected-epoch fold-3 value (0.5583); not a post-processing result. Post-processing changed it by +0.0004 / −0.006 |
| E00 0.505 (§2) vs 0.498 (§3) | Mean of per-fold IoUs vs IoU of pooled pixels from both folds |
| Production FPN 0.4624 (R2) vs E00 ≈ 0.50 (validation) | Different data: R2 is another scene; validation blocks are from the training scene. They are not comparable |
