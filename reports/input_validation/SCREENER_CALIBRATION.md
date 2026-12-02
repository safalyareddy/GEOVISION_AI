# Satellite-domain screener: selection, calibration and measured error rates

Date: 2026-11-30 · Probe: `src/utils/assets/domain_probe_v1.json` · Code: `src/utils/domain_screener.py`
Raw results: `screener_calibration_results.json` (per image) and `gate_confusion.json` (full gate).

## 1. What the screener is

The screener is a logistic-regression probe on frozen ImageNet ResNet34 features:
- **Features:** an L2-normalised concatenation of the C5 mean, C5 standard deviation and C4 mean, 1,280 dimensions.
- **Input preprocessing:** shorter side resized to 224 (bicubic), centre-cropped to 224, then ImageNet mean/std normalisation.
- **Encoder weights:** `smp-hub/resnet34.imagenet` at revision `7a57b34f723329ff020b3f8bc41771163c519d0c`. File `model.safetensors` is checked against SHA-256 `6549ccd4…103e`, which matches the LFS hash at that revision on the Hub (verified 2026-11-30).
- **Output:** a score in [0, 1]. **Accept ≥ 0.5497 · ambiguous [0.25, 0.5497) · reject < 0.25**.

The segmentation models were **not** trained or modified. Only the 1,281-parameter probe was fitted.

## 2. Corpus (362 images; not committed — rebuild with `scripts/screening_corpus/`)

| Group | n | Source |
|---|---|---|
| Project Sentinel-2 tiles | 87 | `dataset/`: scene R1 (train/val) is in the calibration split, scene R2 (test) is held out |
| Sentinel-2 L2A previews, full (with no-data wedges) | 54 | Earth Search STAC, 27 AOIs × 2 seasons (2023); © Copernicus/ESA open data |
| Sentinel-2 preview crops (no-data < 5 %) | 37 | same scenes |
| NAIP aerial crops | 18 | 3 Planetary Computer previews (2 calibration, 1 held out) |
| Photos (flowers, animals, objects, nature, a globe of Earth) + WhatsApp-style re-encodes | 86 | macOS stock account pictures; re-encode = EXIF stripped, long side 1,280, JPEG q70 |
| scikit-image / scikit-learn samples | 24 | portrait, cat, coffee, flower, architecture, document scan, text photo, logo, textures (grass, gravel, brick), microscopy, retina, astronomy, Moon |
| Synthetic | 56 | logos, documents, UI screenshots, charts, noise, gradients, solid colours |

**Split rule.** Images are split by *source*: scene, AOI, NAIP image, original photograph or generator seed. Re-encodes and crops of one source never appear on both sides.
- **Calibration:** 203 images (119 positive, 84 negative).
- **Held out:** 159 images (77 positive, 82 negative).

## 3. Selection history (disclosed in full)

1. **Your working-tree CLIP zero-shot screener** (`openai/clip-vit-base-patch32`, thresholds 0.040 / 0.025) accepted 25 of 166 negatives, including a logo (score 0.47) and a document page (0.53). Re-tuning its threshold on calibration data still gave 6.5 % false rejects and 2.4 % false accepts on the held-out split.
2. **CLIP + linear probe** gave 2.6 % false rejects and 2.4 % false accepts on the held-out split. However, its vision tower peaked at 837 MB RSS (fp32) and 1,006 MB (bf16), which does not fit the 1 GB Streamlit Community Cloud budget alongside the segmentation models.
3. **ResNet34-ImageNet + linear probe** gave 1.3 % false rejects and 0 % false accepts on the held-out split, at about 85 MB.

**Caveat:** the choice between options 2 and 3 used held-out numbers. The final held-out estimate below is therefore slightly optimistic. A fresh, untouched test set would be needed for an unbiased figure.

## 4. Thresholds and frozen-probe results

**Threshold rule.** Fixed in `scripts/calibrate_domain_screener.py` before scoring the held-out split, and computed from calibration scores only:
- accept = max(0.5, highest calibration negative score + 0.05)
- reject = max(0.01, min(0.25, lowest calibration positive score − 0.05))

**Full gate results** (decode → screen → geo), from `scripts/evaluate_validation_gate.py`:

| Split | Satellite → accept | Satellite → ambiguous | Satellite → reject | Non-sat → accept | Non-sat → ambiguous | Non-sat → reject (D / E) |
|---|---|---|---|---|---|---|
| Calibration | 117 | 2 | 0 | 0 | 9 | 75 (72 / 3) |
| **Held-out** | **72** | **5** | **0** | **0** | **13** | **69 (61 / 8)** |
| All | 189 | 7 | 0 | 0 | 22 | 144 (133 / 11) |

**Held-out rates:**
- False accept: **0 / 82**.
- False reject: **0 / 77**.
- Satellite images needing confirmation: 5 / 77 (6.5 %). All five are full-swath Sentinel-2 previews (scores 0.45–0.53). None of these five scenes yielded any 192-px crop with < 5 % no-data (pure white/black), i.e. they are dominated by no-data or white (cloud/snow/swath-edge) areas.
- Non-satellite images needing confirmation: 13 / 82 (15.9 %): Gaussian noise, a gradient, penguin, turntable, leaf and snowflake photos, and microscopy.

**What 0 / 82 does and does not mean.** It does not mean that zero errors occur in practice. The 95 % upper confidence bound for 0 events in 82 trials is about 3.6 % (rule of three). The corpus is also small, and it lacks some real-world inputs:
- shop photographs other than flowers;
- real phone screenshots;
- Google Earth / Bing / Planet imagery;
- SAR, false-colour composites and drone images.

## 5. Known blind spots

- **Different scale and sensor.** Top-down imagery at a very different scale or from another sensor (drone, SAR, thermal) was not in the corpus.
- **Grayscale input.** Grayscale or panchromatic inputs are rejected as STATE E (not 3-band RGB). This is a deliberate limitation, because the models need RGB.
- **Earth from space.** A photo of the Earth from space (macOS `Earth.heic`, calibration split) scored 0.28 and lands in the ambiguous band. It was not auto-accepted.
- **Fallback when the encoder can't load.** If the encoder cannot be loaded (offline or hash mismatch), screening reports "unavailable". Every non-sample upload then becomes STATE C, needing explicit confirmation. Nothing is accepted automatically.
