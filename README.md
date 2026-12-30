---
title: GeoVision AI Water Segmentation
emoji: 🌊
colorFrom: blue
colorTo: cyan
sdk: docker
app_port: 7860
pinned: false
---

# GeoVision AI — Satellite Water Body Segmentation Platform

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://ai-geovision.streamlit.app/)
[![Hugging Face Model](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model%20Hub-blue)](https://huggingface.co/safalya06/geovision-water-segmentation-models)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A modular computer vision platform for high-resolution surface water detection, segmentation, and hydrological surface area quantification from optical satellite imagery (Sentinel-2).

* **Live Cloud Application**: [https://ai-geovision.streamlit.app/](https://ai-geovision.streamlit.app/)
* **Verified Checkpoints**: [`safalya06/geovision-water-segmentation-models@441a990`](https://huggingface.co/safalya06/geovision-water-segmentation-models)
* **Pinned Commit**: `441a99034b36336c34d86c23cfe9c1a8114ca3a4`
* **Champion Model (FPN-ResNet34)**: SHA-256 `d21fa18c36beabdb0b139364d347a6e97c1cc00e83e9ba92630e9a7795119eb1`

---

## 1. Problem Statement

Automated water body detection from optical remote sensing imagery is a critical capability for flood monitoring, reservoir storage tracking, and drought assessment. However, applying standard deep learning segmentation models directly to satellite tiles reveals fundamental technical challenges:

1. **Extreme Class Imbalance**: In optical satellite imagery, land dominates over surface water. In our Sentinel-2 benchmark dataset, water coverage across splits is: **3.89%** in train (306 tiles), **5.51%** in validation (54 tiles), and **13.38%** in the held-out test split (54 tiles), resulting in **4.13%** across the training/validation pool and **5.34%** overall across all 414 tiles (an overall 17.7:1 land-to-water ratio).
2. **The Accuracy Paradox**: Under severe imbalance, a trivial classifier predicting all background achieves **86.62% pixel accuracy** on the held-out test split (3,065,298 / 3,538,944 land pixels) while capturing **0.0% of genuine water bodies**, completely failing as a detection system.
3. **Fine-Boundary & Thin-Stream Degradation**: Standard segmentation decoders (such as ASPP in DeepLabV3+ or downsampled Transformer patches in SegFormer) lose narrow river tributaries and coastal boundaries through successive spatial pooling.

GeoVision AI evaluates multi-architecture segmentation models (**Feature Pyramid Networks (FPN)**, **UNet++**, **DeepLabV3+**, **SegFormer**), diagnoses systematic false negatives, and implements asymmetric recall-prioritized loss functions (**Tversky Loss** and **Focal Tversky Loss**) to achieve balanced precision and recall.

---

## 2. System Architecture

```mermaid
graph TD
    subgraph Data Pipeline
        S2[Sentinel-2 10m Imagery & Binary Water Masks] --> Split[scripts/split_dataset.py<br/>306 Train / 54 Val / 54 Test]
        Split --> DatasetLoader[src/data/dataset.py<br/>SatelliteWaterDataset]
    end

    subgraph Modeling & Loss Engine
        DatasetLoader --> Models[src/models.py<br/>build_model]
        Models --> FPN[Feature Pyramid Network<br/>ResNet-34 Backbone]
        Models --> UNetPP[UNet++<br/>Nested Dense Skips]
        Models --> DeepLab[DeepLabV3+<br/>Atrous Spatial Pyramid Pooling]
        Models --> SegFormer[SegFormer<br/>Vision Transformer]
        FPN & UNetPP & DeepLab & SegFormer --> Losses[src/loss.py<br/>Hybrid Dice-Focal / Focal Tversky Loss]
    end

    subgraph Optimization & Serialization
        Losses --> Trainer[src/train.py<br/>PyTorch Lightning]
        Trainer --> Checkpoints[checkpoints/<br/>State Dicts .pth]
        Checkpoints --> ONNX[scripts/export_onnx.py<br/>ONNX Graph Export]
    end

    subgraph Serving & UI
        Checkpoints & ONNX --> UI[app.py<br/>Streamlit UI Dashboard :7860]
    end
```

---

## 3. Verified Benchmark Results

### Water-class results on the test scene

Produced by `evaluate.py`: TP, FP, FN and TN are summed over all 54 test tiles, then scored for the **water class**.

| Model | Threshold | Water IoU | Water F1 | Precision | Recall | Pixel accuracy |
|---|---|---|---|---|---|---|
| All no-water baseline | n/a | 0.0000 | 0.0000 | n/a | 0.00% | 86.62% |
| UNet++ (earliest saved) | 0.50 | 0.1171 | 0.2096 | 20.85% | 21.07% | 78.73% |
| UNet++ (earliest saved) | 0.45 (from val) | 0.1228 | 0.2188 | 21.24% | 22.57% | 78.43% |
| DeepLabV3+ (earliest saved) | 0.50 | 0.1338 | 0.2361 | 13.38% | 100.00% | 13.38% |
| DeepLabV3+ (earliest saved) | 0.05 (from val) | 0.1338 | 0.2361 | 13.38% | 100.00% | 13.38% |
| UNet++ (final) | 0.50 | 0.3623 | 0.5319 | 80.37% | 39.75% | 90.64% |
| UNet++ (final) | 0.75 (from val) | 0.3503 | 0.5189 | 81.40% | 38.08% | 90.55% |
| DeepLabV3+ (final) | 0.50 | 0.3365 | 0.5036 | 78.57% | 37.05% | 90.22% |
| DeepLabV3+ (final) | 0.95 (from val) | 0.2503 | 0.4004 | 85.52% | 26.14% | 89.52% |
| FPN (final) | 0.50 | 0.4624 | 0.6323 | 75.81% | 54.24% | 91.56% |
| FPN (final) | 0.55 (from val) | 0.4603 | 0.6304 | 76.12% | 53.79% | 91.56% |

FPN at 0.50 is the reported model. "From val" thresholds were chosen on validation data only, but that split leaks (see below), so they are not better operating points.

**Why IoU and not accuracy.** The test scene is 13.38% water, so predicting "no water" everywhere already scores 86.62% accuracy while finding no water at all. Water IoU is TP / (TP + FP + FN): it ignores the easy land pixels, and that baseline scores 0.

**Splits**

| Split | Tiles | Water pixels | Source scene |
| :--- | :---: | :---: | :--- |
| Train | 306 | 3.89% | `X_train.tif`, 256 px windows every 128 px |
| Validation | 54 | 5.51% | `X_train.tif`, same windows as train |
| Test | 54 | 13.38% | `X_test.tif`, no overlap between tiles |

- **Validation leaks:** neighbouring windows overlap by half and were split at random, so 100% of validation pixels also appear in training tiles.
- **Test does not overlap train**: the GeoTIFF coordinates of the two scenes are disjoint. But test is a single scene and was viewed during development. The model was also picked using it, so the scores may be optimistic.
- **Labels are approximate:** the masks were rasterised from a Nepal river shapefile, not drawn on these images.
- **No-data pixels** (59,045 in test) are black, labelled no-water, and included in the counts. `results/metrics.json` also reports every model without them.
- **The 89.38% baseline does not reproduce.** `MODEL_CHECKPOINT_REGISTRY.md` attributes it to the UNet++ file with SHA-256 `e9ac1bed…`. That file is "UNet++ (earliest saved)" above, and it scores 78.73% accuracy and 0.1171 water IoU.

**ONNX (FPN):** 48.45 ms mean CPU time per tile (Intel(R) Xeon(R) Processor @ 2.30GHz, 4 CPUs), with 0 mask pixels different from PyTorch across the test set.

**Reproduce** (downloads the public dataset and the checkpoints, and checks every file's SHA-256):

```bash
pip install -r requirements-dev.txt && python scripts/rebuild_dataset.py && python evaluate.py
```

Outputs: [`results/metrics.json`](results/metrics.json), [`results/metrics.md`](results/metrics.md) and six example tiles in [`results/examples/`](results/examples), including two failures.

Dataset: [water bodies in satellite imagery](https://www.kaggle.com/datasets/tekbahadurkshetri/water-bodies-in-satellite-imagery) by tekbahadurkshetri, CC BY-SA 4.0.

### Retraining with leak-free validation (did not beat the deployed model)

`scripts/train_spatial.py` retrained FPN-ResNet34 with three changes: spatial validation folds that share no pixels with training, the near-infrared band, and leaving doubtful training labels out of the loss. Test masks were not changed.

| Version | Validation IoU at 0.50 (3 folds pooled) | Per fold |
|---|---|---|
| RGB | 0.3979 | 0.4793, 0.2606, 0.4264 |
| RGB + near-infrared | 0.4922 | 0.5552, 0.3339, 0.5623 |
| RGB + near-infrared, doubtful labels ignored (selected) | 0.4995 | 0.5432, 0.3389, 0.5900 |

Only the selected version and the RGB control were scored on the test scene:

| Model | Threshold | Water IoU | Water F1 | Precision | Recall | Pixel accuracy |
|---|---|---|---|---|---|---|
| **Deployed FPN (final)** | 0.50 | **0.4624** | **0.6323** | 75.81% | 54.24% | 91.56% |
| Retrained, selected | 0.50 | 0.3649 | 0.5347 | 87.40% | 38.52% | 91.03% |
| Retrained, selected | 0.75 (from val) | 0.3474 | 0.5156 | 88.28% | 36.42% | 90.84% |
| Retrained, RGB control | 0.50 | 0.2832 | 0.4414 | 35.37% | 58.68% | 80.12% |
| Retrained, RGB control | 0.90 (from val) | 0.2785 | 0.4357 | 36.66% | 53.69% | 81.39% |

- **The deployed model stays.** The selected version is more precise but misses more water, so its IoU is lower.
- **The RGB control is also below the deployed model**, so this training recipe (12 epochs, one seed) is itself weaker on the test scene. The original training script is not in this repository, so the cause was not isolated.
- **Against that control, the two changes together scored higher** on validation and on test. This is one seed and one test scene, so it is a lead, not proof.
- Validation and test IoU are not comparable: they come from different scenes with different water shares.

Full numbers: [`results/retraining.json`](results/retraining.json).

### Historical experiment table

These are the earlier recorded results. The final UNet++, DeepLabV3+ and FPN rows at 0.50 are reproduced above. The UNet++ baseline row (89.38%) does **not** reproduce from the checkpoint it is attributed to (see above). The DeepLabV3+ and SegFormer baseline checkpoints are not published, so those rows are unverified, and the final SegFormer was not re-run.

All models were evaluated on the identical **54 held-out test patches** ($256 \times 256$, totaling **3,538,944 test pixels** containing 473,646 ground-truth water pixels and 3,065,298 land pixels). Evaluations were executed deterministically at frozen baseline threshold $\tau = 0.50$ (the $\tau^* = 0.60$ rows used a threshold tuned on the validation patches, which overlap the training tiles).

| Model Architecture & Experiment | Model Class | Decision Threshold ($\tau$) | Pixel Accuracy (%) | Water Precision (%) | Water Recall (%) | Macro Dice | Macro IoU | Micro Dice | Micro IoU | True Positives (TP) | False Positives (FP) | False Negatives (FN) | True Negatives (TN) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **UNet++ (Exp1 Baseline)** | Baseline | 0.50 | 89.38% | 76.55% | 29.76% | 0.3032 | 0.2035 | 0.4285 | 0.2727 | 140,936 | 43,163 | 332,710 | 3,022,135 |
| **DeepLabV3+ (Exp2 Baseline)** | Baseline | 0.50 | 89.47% | 89.70% | 24.07% | 0.2211 | 0.1464 | 0.3795 | 0.2342 | 113,995 | 13,091 | 359,651 | 3,052,207 |
| **SegFormer-B0 (Exp3 Baseline)** | Baseline | 0.50 | 87.59% | 85.84% | 8.74% | 0.1083 | 0.0615 | 0.1586 | 0.0861 | 41,385 | 6,828 | 432,261 | 3,058,470 |
| **Improved UNet++ (EXP01 Tversky)** | Improved | 0.50 | 90.64% | 80.37% | 39.75% | 0.3872 | 0.2718 | 0.5319 | 0.3623 | 188,256 | 45,992 | 285,390 | 3,019,306 |
| **Improved DeepLabV3+ (EXP04 Focal Tversky)** | Improved | 0.50 | 90.22% | 78.57% | 37.05% | 0.3636 | 0.2542 | 0.5036 | 0.3365 | 175,501 | 47,872 | 298,145 | 3,017,426 |
| **Improved SegFormer-B0 (EXP05 Focal Tversky)** | Improved | 0.50 | 87.03% | 52.51% | 32.75% | 0.3414 | 0.2275 | 0.4034 | 0.2527 | 155,141 | 140,320 | 318,505 | 2,924,978 |
| **Improved FPN (EXP06 Focal Tversky) — CHAMPION** | **Champion** | **0.50** | **91.56%** | **75.81%** | **54.24%** | **0.4580** | **0.3328** | **0.6323** | **0.4624** | **256,886** | **81,954** | **216,760** | **2,983,344** |
| **Improved FPN (EXP06 Calibrated)** | Calibrated | 0.60 | 91.56% | 76.45% | 53.35% | 0.4544 | 0.3295 | 0.6284 | 0.4582 | 252,677 | 77,835 | 220,969 | 2,987,463 |

> [!NOTE]
> Detailed per-image breakdown, statistical distributions, and metric definitions are documented in [`reports/model-evaluation.md`](reports/model-evaluation.md) and [`reports/benchmark-results.csv`](reports/benchmark-results.csv).

---

## 4. Visual Evidence & Diagnostics

### Precision-Recall Curves
Precision-recall dynamics across decision thresholds ($0.10 \le \tau \le 0.90$). The champion FPN model maintains superior recall without steep precision degradation:

![Precision-Recall Curves](docs/images/precision_recall_curve.png)

### Normalized Confusion Matrices
Pixel-level confusion matrices demonstrating the progressive reduction of false negative water pixels:

![Confusion Matrices](docs/images/confusion_matrices.png)

### Segmentation Sample (Patch 0010 — Inland Lake & Estuary)
Sample prediction illustrating high-fidelity shoreline extraction:

![Prediction Sample](docs/images/prediction_overlay_sample.png)

---

## 5. Technology Stack

## 5. Technology Stack

- **Machine Learning & Core**: PyTorch 2.x, PyTorch Lightning, Segmentation Models PyTorch (SMP), Transformers (Hugging Face).
- **Optimization & Runtime**: ONNX Runtime (CPU execution provider, Opset 18/14), onnxscript.
- **Frontend Dashboard**: Streamlit, PIL, Matplotlib, NumPy, Pandas.
- **Testing & Code Quality**: Pytest (unit, integration, model-registry, input-gate acceptance and Streamlit AppTest UI tests; see `reports/input_validation/` for the latest recorded run).
- **Containerization & CI**: Docker, Docker Compose, GitHub Actions.

---

## 6. Installation & Quickstart

### Prerequisites
- Python 3.10 or 3.11
- Git

### Local Setup
```bash
# 1. Clone the repository
git clone https://github.com/safalyareddy/GEOVISION_AI.git
cd GEOVISION_AI

# 2. Create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate

# 3a. Production runtime only (what Streamlit Cloud installs; no PyTorch)
pip install --upgrade pip
pip install -r requirements.txt

# 3b. Full research / export / test stack (CPU PyTorch)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt

# 4. Build the hash-verified ONNX serving artifacts from the verified checkpoints (needs 3b)
PYTHONPATH=. python scripts/export_serving_artifacts.py

# 5. Run the full automated test suite (needs 3b)
PYTHONPATH=. pytest tests/ -v
```

---

## 7. Execution

### Launch Streamlit Interactive Dashboard
```bash
streamlit run app.py --server.port 8501
```
Navigate to `http://localhost:8501`, upload an image (or use the bundled dataset tile) and press **Run water
segmentation**. The app shows the original image, the predicted mask, an overlay, pixel-based water coverage, the
number of water pixels, the measured inference latency, and download buttons for the mask and overlay. Area in km² is
shown only for GeoTIFFs with verified georeferencing. There are no model, engine or threshold controls: one
FPN-ResNet34 model on ONNX Runtime (CPU) at the fixed production threshold τ = 0.50. Image metadata and measurement
assumptions are in a collapsible section per image. Details and deployment steps: `docs/APP_DEPLOYMENT.md`.

*(The legacy FastAPI microservice has been retired.)*

---

## 8. Docker & Cloud Deployment

### Run Containerized Streamlit Application (Hugging Face Spaces & Local Docker)
The root `Dockerfile` provides a containerized environment conforming to the **Hugging Face Docker Space SDK**:
- Non-root user execution (`UID 1000`, `appuser`).
- Native execution via `docker/entrypoint.sh` running Streamlit on public port `7860`.
- Cryptographic SHA-256 validation of model checkpoints with automatic Hugging Face Model Hub download.

```bash
# 1. Build production container
docker build -t geovision-ai:latest .

# 2. Run container (Streamlit UI exposed on port 7860)
docker run -p 7860:7860 geovision-ai:latest
```
Navigate to `http://localhost:7860` for the interactive dashboard.

### Run via Docker Compose
```bash
docker compose up -d --build
```
Navigate to `http://localhost:7860`.

---

## 9. Model Checkpoints & Cryptographic Verification
 
Model weights are saved as PyTorch state dictionaries (`.pth`). Checkpoint checksums and architectures are cataloged in `src/utils/model_registry.py` and pinned to Hugging Face Hub commit `441a99034b36336c34d86c23cfe9c1a8114ca3a4`:

| Architecture | Status | Checkpoint File | Size | SHA-256 Cryptographic Checksum |
| :--- | :--- | :--- | :---: | :--- |
| **FPN (Champion)** | 🏆 Champion | `fpn_best.pth` | 88.5 MB | `d21fa18c36beabdb0b139364d347a6e97c1cc00e83e9ba92630e9a7795119eb1` |
| **UNet++** | Production | `unet_plusplus_best.pth` | 99.7 MB | `497e246ef79d87f3b2255cc119e7ab8bd0045d48caf3d4710e9f6738e56c4548` |
| **DeepLabV3+** | Production | `deeplabv3_plus_best.pth` | 85.8 MB | `6c7c6dd4835d29be34b9eda03bdfca878914749a526c44cade99906cc1b1b827` |
| **SegFormer** | Production | `segformer_best.pth` | 14.3 MB | `2c762a52a5aa5cafb6aecb698bf483257fd5279bce3f3af7368850ba9354e986` |

### Production Serving Runtime (`src/serving.py`)
The deployed app serves **one model** — FPN-ResNet34 (Focal Tversky loss) — as a hash-verified ONNX graph on
**ONNX Runtime (CPU)**, with one preprocessing pipeline (RGB/255, bilinear 256×256) and one documented operating
threshold, **τ = 0.50**. There is no PyTorch in the serving process and no model switching.

| Production model | Source checkpoint (SHA-256) | Served artifact (SHA-256) | Size |
| :--- | :--- | :--- | :---: |
| FPN – ResNet34 | `checkpoints/fpn_best.pth` (`d21fa18c…`) | `fpn.onnx` (`66f030a8…`) | 92.6 MB |
| Input-gate screener | `smp-hub/resnet34.imagenet@7a57b34` | `domain_screener.int8.onnx` (`1dc9673e…`) | 21.5 MB |

Measured on the 54 tiles of test scene R2 at τ = 0.50 (reproduced exactly through the production path by
`scripts/verify_serving_runtime.py` and `tests/test_serving.py`):

| IoU | Dice | Precision | Recall | Pixel acc. | TP | FP | FN | TN | FPR | FNR |
| :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: | :---: | :---: |
| 0.4624 | 0.6323 | 0.7581 | 0.5424 | 0.9156 | 256,886 | 81,954 | 216,760 | 2,983,344 | 0.027 | 0.458 |

R2 is a different region from the training scene (no shared pixels), but it is a **single scene** and was inspected
during earlier development, so it is a diagnostic, not proof of geographic generalisation.

- **Why this model.** In leak-free spatial validation (`research/`), no alternative architecture, loss or
  augmentation beat this recipe consistently across folds. UNet and UNet++ improved boundary IoU (+0.02–0.03)
  but not overall IoU, at 2–3× the latency for UNet++. Details: `research/reports/02_RESEARCH_RESULTS.md`.
- **Parity.** The ONNX graph matches the PyTorch checkpoint on 108 genuine tiles (max |Δp| 3.0e-5; 1 differing
  pixel in 7.1 M at τ 0.5). Median latency about 40 ms per 256×256 tile (Apple M4, 2 threads).
- **Memory (measured, macOS arm64, production-only environment).** Peak RSS: app open 138 MB (no model loaded),
  sample inference 307 MB, maximum 2048×2048 upload 566 MB (PNG) / 641 MB (16-bit GeoTIFF). Larger images are rejected.
- **Artifacts.** `src/serving_artifacts.json` pins both files by SHA-256; they are resolved from
  `build/serving_artifacts/` (built by `scripts/export_serving_artifacts.py`) or, on the cloud, from the Hugging Face
  repo `serving/v1/` at the pinned revision `f8ab657` (whose files match the manifest hashes). A file with the wrong
  hash is never loaded.
- **Dependencies.** `requirements.txt` is the production runtime only (Streamlit, ONNX Runtime, NumPy, Pillow,
  OpenCV-headless, tifffile, huggingface_hub, pandas). `requirements-dev.txt` adds PyTorch and the research and test
  stack.

### Input Validation Gate (`src/utils/input_validator.py`)
Every upload is validated once before any model runs; the app's ONNX path (`src.serving.segment_probabilities()`)
and the offline PyTorch reference (`src.inference.segment_probabilities()`) both refuse any input that did not pass
the gate.
Three separate decisions are reported in separate fields:

1. **File validity** (`src/utils/image_decoding.py`): real decoding by content (PNG / JPEG / TIFF incl. 16-bit,
   float and multi-band GeoTIFF via `tifffile`), size / pixel / aspect-ratio limits, truncation and NaN checks.
   Non-8-bit data is converted with an explicit, *labelled* reflectance assumption instead of being truncated.
2. **Remote-sensing domain screening** (`src/utils/domain_screener.py`): logistic probe on frozen ImageNet
   ResNet34 features (pinned, hash-verified weights), thresholds calibrated on a calibration split and measured
   on a held-out split (`reports/input_validation/`). It is a statistical screen, not proof.
3. **Geospatial metadata** (`src/utils/geotiff.py`): CRS type and units from the GeoKeyDirectory, transform from
   pixel-scale/tiepoint or the transformation matrix. Projected CRSs need known units; geographic CRSs use
   per-row spherical cell areas; nothing is assumed to be metres.

| State | Meaning | Segmentation | Area |
|---|---|---|---|
| A | satellite-like + internally consistent georeferencing | yes | from the embedded transform |
| B | satellite-like (or bundled sample), no usable georeferencing | yes | unavailable (no pixel size is assumed; coverage is reported as a percentage) |
| C | ambiguous / screening unavailable / conflicting evidence | only after explicit user confirmation (recorded as confirmation, not verification) | as A/B |
| D | screened as non-remote-sensing (photos, logos, documents, screenshots) or blank | blocked | — |
| E | corrupt, unsupported, single-band, oversized, malformed | blocked | — |

Measured on a 362-image labelled corpus (196 genuine satellite/aerial, 166 non-satellite):
0 non-satellite images auto-accepted, 0 satellite images auto-rejected; 7 satellite and 22 non-satellite images
fall in the ambiguous band. See `reports/input_validation/INPUT_VALIDATION_REPORT.md` for the confusion matrices,
their limits, and the PyTorch/ONNX parity results.

**Zero-Uninitialized Policy**: inference with random, fallback, or unverified weights is disallowed.

---

## 10. Limitations & Engineering Scope

1. **Geographic Distribution**: The benchmark dataset consists of regional Sentinel-2 optical scenes. Universal generalization is not claimed without regional fine-tuning across unseen geographic domains.
2. **Optical Sensor Constraints**: Cloud cover, dense haze, and sun glint impede optical surface reflectance. Operational remote sensing in production typically pairs optical imagery with Synthetic Aperture Radar (SAR, Sentinel-1) or multi-spectral indices (MNDWI).
3. **Physical Area Estimation**: Water area is only computed from embedded, internally consistent GeoTIFF georeferencing. For images without it, area is unavailable unless the user switches on the nominal 10 m approximation, which is labelled as an approximation and never as a measurement. Embedded tags are checked for consistency, not against ground truth.
4. **Input radiometry**: The models were trained on dark 8-bit Sentinel-2 RGB exports from two source regions. Other sensors, contrast-stretched imagery (e.g. web-map screenshots) and 16-bit data converted with the assumed reflectance scaling are flagged and are less reliable.
5. **Domain screening is statistical**: it was calibrated on a few hundred images and can misclassify unusual inputs; ambiguous inputs require explicit user confirmation.

---

## 11. License

This project is licensed under the [MIT License](LICENSE).

