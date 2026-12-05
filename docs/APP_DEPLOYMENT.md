# GeoVision AI production app: behaviour, verification and deployment (2026-12-05)

## 1. What the app is

- **One model:** FPN-ResNet34, the E00 production champion.
- **One engine:** ONNX Runtime with `CPUExecutionProvider`. The app never imports PyTorch.
- **Fixed threshold:** τ = 0.50, the verified production value.
- **No user controls** for model, engine or threshold.

| Item | Value |
|---|---|
| Served graph | `fpn.onnx`, SHA-256 `66f030a847837c466b924ed4a5f8a2bf0c76e89b6051f1bc097e7e35f378e781` (92.6 MB) |
| Exported from | `checkpoints/fpn_best.pth`, SHA-256 `d21fa18c36beabdb0b139364d347a6e97c1cc00e83e9ba92630e9a7795119eb1` (unchanged) |
| Input-gate screener | `domain_screener.int8.onnx`, SHA-256 `1dc9673e…` (21.5 MB) |
| Artifact source (cloud) | Hugging Face `safalya06/geovision-water-segmentation-models`, `serving/v1/`, revision `f8ab65762de4676796710569e23cefb23a830444` (pinned in `src/serving_artifacts.json`) |
| Artifact source (local) | `build/serving_artifacts/` (gitignored; built by `scripts/export_serving_artifacts.py`) |
| Hash check | Every artifact is SHA-256-checked before loading; a mismatch is an error, never a fallback |

**Page layout:**
1. Header.
2. Production-model information (sidebar).
3. Image upload, or the bundled dataset tile.
4. "Image Metadata & Measurement Assumptions", a collapsed section.
5. **Run water segmentation**: the model loads only when this is pressed.
6. Results:
   - original image, predicted mask, overlay;
   - water coverage %, water pixels, measured latency;
   - area: km² only with verified georeferencing, otherwise "Unavailable";
   - download buttons for the mask (original resolution) and the overlay.
7. "Verified model performance": 4-fold spatial CV and the R2 evaluation, shown separately.
8. "Methodology and limitations".

**Image handling:**
- Every upload is decoded by content and screened by `src/utils/input_validator.py`.
- **Satellite-like images run**, whether ordinary RGB or GeoTIFF.
- **Ambiguous images run only after the user ticks a confirmation box**, which is recorded as confirmation, not
  verification.
- **Non-satellite or invalid images are blocked**, with the reason shown.
- Uploads are labelled "User-provided image — provenance not independently verified".
- No 10 m pixel size is assumed for images without georeferencing.

**Removed from the public interface:**
- the model selector, engine radio and threshold slider;
- the multi-architecture, benchmark and methodology tabs;
- the reference-mask tab;
- the repeated "User-Declared Satellite (Nominal Approximation Mode)" banner.

The research code, configurations, checkpoints and reports are unchanged in the repository.

## 2. The "0.00 % predicted water" investigation

Script: `scripts/diagnose_production_inference.py`. Output: `reports/production_inference_diagnosis.json`.
It runs genuine dataset tiles end to end through the production path, the PyTorch reference, and the preprocessing of
the previously deployed `main` app.

**Pipeline checks, all correct:**
- The correct graph is loaded and hash-verified.
- The input is (1, 3, 256, 256) float32 RGB/255, bilinear, NCHW, identical to training (max difference 0.0).
- The output is logits (1, 1, 256, 256), converted with a sigmoid and thresholded at 0.50.
- The mask is resized back to the original size with nearest neighbour.
- ONNX vs PyTorch: maximum probability difference ≤ 1.6e-5, mask agreement 100 %.

| Input | Predicted water | Labelled water | IoU | Dice |
|---|---|---|---|---|
| `dataset/val` tile with the most water (PNG) | 32,789 px (50.0 %) | 37,952 px | 0.744 | 0.853 |
| same tile as JPEG (q 90) | 41.9 % | 37,952 px | 0.634 | 0.776 |
| same tile, contrast-stretched to display brightness | **0.04 %** | 37,952 px | 0.0007 | 0.0014 |
| same tile as 16-bit GeoTIFF: current app | 50.0 % | 37,952 px | 0.744 | 0.853 |
| same tile as 16-bit GeoTIFF: **old `main` app** | **0.0 %** | — | — | — |
| `dataset/val` tile with no water | 0 px (0 %) | 0 px | — | — |
| bundled R2 tile `patch_0047` | 12.6 % | 5,326 px | 0.491 | 0.659 |

`dataset/val` tiles overlap the production model's training scene, so these numbers check the pipeline. They do not
estimate generalisation.

**Causes of 0.00 %:**
1. **Model limitation.** The model was trained on very dark 8-bit exports, with pixel values up to about 0.22 of full
   scale. Bright or contrast-stretched imagery, such as web maps and screenshots, is outside that range, and water is
   largely missed. The app now shows one explicit warning for such images. The threshold and model are unchanged,
   and no non-zero result is forced.
2. **A decoding bug in the old `main` app.** It read 16-bit GeoTIFFs with PIL into near-black values (max 0.03),
   which predicts nothing. The current decoder (`src/utils/image_decoding.py`) converts them with a labelled
   reflectance assumption.

## 3. Verification (local, 2026-12-05)

- **Full test suite:** `python -m pytest -q` gives 234 passed. That is the 225 pre-existing tests plus 9 in
  `tests/test_app_simplification.py`.
- **What the new tests exercise, all through the real app with the real model:**
  - JPG and PNG uploads;
  - a positive validation tile (non-empty) and an empty tile (exactly 0.00 %);
  - a bright image (one reliability warning);
  - a georeferenced GeoTIFF (CRS, 10 m GSD and km² taken from the file's tags);
  - two download buttons;
  - no banner text, tabs, selectbox, radio or slider;
  - the whole app running with `torch` imports blocked (ONNX only).
- **Latency:**
  - The app shows the measured forward-pass time of each run.
  - The reference figure is a 39.5 ms median per 256×256 tile, on an idle Apple M4 with ONNX Runtime on 2 threads
    (`research/reports/latency_memory.json`).
  - Per-run figures recorded during this work (about 130–200 ms) were taken while research training ran on the same
    machine.

## 4. Deploying it yourself (Streamlit Community Cloud)

1. Review and commit the files listed in the change summary to a branch, then merge it into the branch the app
   deploys from. This is done by you, in your own Git client.
2. Settings in the Streamlit Community Cloud app:
   - main file: `app.py`;
   - Python: **3.11** (tested);
   - dependencies: `requirements.txt` (ONNX Runtime, no PyTorch);
   - no secrets are needed, because the Hugging Face repository is public.
3. On first run the app downloads `fpn.onnx` and `domain_screener.int8.onnx` (about 114 MB) from the pinned
   revision and verifies their SHA-256. Expected peak memory is about 300 MB for the sample, and up to about
   650 MB for a 2048 px upload.
4. Smoke test after deployment:
   - **Bundled tile:** press Run. Expect coverage 12.63 %, and IoU 0.4911 in the "compare with its dataset label"
     section.
   - **JPG of a dataset tile:** non-empty mask, area "Unavailable", no blue banner.
   - **Metadata section:** open "Image Metadata & Measurement Assumptions" and check its rows are present.
   - **Downloads:** both buttons return PNG files.
   - **Sidebar:** shows the SHA-256 and "loaded and hash-verified" after the first run.
5. **Rollback:** redeploy the previous commit. No model files change with this update.

## 5. Local run

```bash
pip install -r requirements.txt               # production runtime (no PyTorch)
streamlit run app.py --server.port 8501
python scripts/diagnose_production_inference.py   # needs requirements-dev.txt (PyTorch reference comparison)
```
