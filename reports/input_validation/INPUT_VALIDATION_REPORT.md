# Input validation, satellite-domain safety and inference reliability — audit and fix

Date: 2026-11-30 · Branch: `fix/satellite-input-validation-gate` (from `main` @ `23a1480`, uncommitted)
Nothing has been committed, pushed or deployed. The live app still runs `23a1480`.

## 0. Starting state (before any change)

- **Git:** `main` @ `23a1480` (= `origin/main`).
- **Uncommitted work in progress** (preserved, and built on rather than reverted):
  - `app.py`, `src/inference.py` and `src/utils/input_validator.py` (a CLIP zero-shot validator);
  - four test files;
  - an untracked `tests/test_validation_gate.py`.
  - A full backup of that state was taken before editing (diff plus tarball, kept outside the repo).
- **Test baseline on that working tree:** 166 passed, 11 failed (`pytest_baseline_before_changes_2026-11-30.txt`).
- **Checkpoints (local):** each matches the registry SHA-256 and the LFS SHA-256 at the pinned HF revision `441a990…`. See `checkpoint_sha256_verification.json`.
  - FPN: `d21fa18c…`
  - UNet++: `497e246e…`
  - DeepLabV3+: `6c7c6dd4…`
  - SegFormer: `2c762a52…`
- **Preprocessing used in training** (`experiments/2026_water_segmentation_improvement/dataset_advanced.py`): RGB/255 with no ImageNet normalisation. The app matched this.
- **Observation, not caused by this work:** `checkpoints/unet_plusplus_best.pth` was replaced on 2026-11-05.
  - Its size went from 104,522,639 to 104,528,035 bytes, compared with the 2026-10-21 audit.
  - The October file is not in the repository. The `.pth` files in `checkpoints/experiments/` are untouched.

## 1. Root cause — false acceptance (logos, flower photos accepted)

The deployed validator (`src/utils/input_validator.py` @ `23a1480`, `classify_input_image`) had **no domain screening**. Its decision chain was:

1. Reject blank images.
2. Reject an image as a photo only if **≥35 % of pixels are very saturated *and* the filename contains a word like "flower"**.
3. Reject consumer-camera EXIF.
4. Otherwise, **fall through to `USER_DECLARED_SATELLITE_UNVERIFIED`** and apply 10 m GSD area by default.

Any non-blank image without a phone EXIF block therefore passed, including:
- logos;
- screenshots;
- WhatsApp or downloaded photos (their EXIF is stripped);
- flower photos without the word "flower" in the filename.

**Reproduction:**
- **Labelled corpus:** the deployed validator accepted **148 of 166** non-satellite images (89 %).
- **Live app:** on https://ai-geovision.streamlit.app (commit `23a1480`, checked 2026-11-30), a synthetic "FLOWER SHOP" logo PNG was accepted with exactly the reported message: *"User-Declared Satellite (Nominal Approximation Mode): … nominal 10m GSD applied"*. The Run button was enabled.

**The working-tree CLIP replacement improved this but did not fix it.** It used thresholds of 0.040 / 0.025 on a 12-way softmax and still accepted 25 of 166 negatives, including a logo (0.47) and a scanned document (0.53).

## 2. Root cause — false rejection / corruption of genuine satellite images

Reproduced with format variants of a genuine project tile (a one-off harness kept outside the repo; the same cases are now permanent tests in `tests/test_input_gate_acceptance.py` and `tests/test_input_validator.py`). The deployed code decoded every upload with PIL and `convert("RGB")`:

| Genuine input | Deployed behaviour | Cause |
|---|---|---|
| Single-band uint16 GeoTIFF | **Rejected:** "Blank or uniform image detected (blank white image, std 0.00)" | PIL clips `I;16` samples to 255, so the tile became pure white |
| Float32 reflectance GeoTIFF | **Rejected:** "Corrupted or unreadable image file: UnidentifiedImageError" | PIL cannot decode 3-band float32 TIFF |
| GeoTIFF over 10 MB | **Rejected:** "Oversized upload" | 10 MB cap (also enforced in `.streamlit/config.toml`) |
| 3- or 4-band uint16 GeoTIFF | **Accepted as "Verified Geospatial", but the model received values 2–9** | PIL keeps only the high byte of 16-bit RGB: silent data corruption |

The working-tree version still decoded through PIL, so it had the same defects.

## 3. Other defects found and fixed

1. **Area scaling bug (app and `src/inference.py`).** Water pixels were counted on the **256×256** model mask and multiplied by the *original* pixel area. For any non-256 input the area was wrong, e.g. 16× too small for a 1024×1024 image. Area is now computed on the full-resolution mask.
2. **Fabricated georeferencing for the bundled sample.** The sample was labelled STATE A "verified geospatial", with CRS "Sentinel-2 Level-1C Calibrated Grid (EPSG:32632 UTM)" and "calibrated" area. The dataset provenance is undocumented and the PNG has no CRS, so it is now STATE B with area unavailable.
3. **Degrees and units guessed from magnitudes.** A pixel scale below 0.05 was treated as degrees, and everything else as metres, even when the CRS units were unknown. The GeoKeyDirectory is now parsed (model type, EPSG, `ProjLinearUnitsGeoKey`), and unknown units are never assumed.
4. **Stale mask on threshold change.** The stored mask was the one thresholded at run time, but it was relabelled with the current τ. Probabilities are now stored, and τ is applied at display time.
5. **Weak staleness key.** The input-change key was filename plus byte length. It is now SHA-256 of the content.
6. **Bypass paths.** `predict(..., validate=False)` existed, and `predict_all` called it internally, which also forced nominal area. NumPy arrays could never pass the gate. The bypass is removed, and arrays are decoded properly.
7. **Unverified ONNX graphs.** ONNX graphs were loaded from `checkpoints/onnx/<model>.onnx` with no link to the checkpoint they came from. They are now exported to `<model>-<sha12>.onnx` with a provenance sidecar recording the source checkpoint SHA-256. Your older files are left untouched.
8. **Hard-coded Git fallback.** The sidebar's Git-commit fallback was a hard-coded `d6075ae`. It now reads `unknown`.
9. **Unpinned CLIP weights.** The working-tree validator downloaded about 605 MB of CLIP weights from an unpinned revision at runtime.

## 4. Final architecture

```
upload bytes ──► image_decoding.decode_upload ──► (E) invalid / unsupported
                    │  real dtype + bands (tifffile / cv2 / PIL), size, pixel, aspect, truncation, NaN limits
                    ▼
               blank check ──► (D)
                    ▼
     geotiff.parse_georeference (independent) ──► geospatial_status, CRS, per-row pixel area
                    ▼
     bundled-sample SHA-256 match ──► (B, domain = PROJECT_SAMPLE)
                    ▼
     domain_screener.screen ──► reject (D) | ambiguous (C) | satellite
                    ▼                       + consumer-camera EXIF => (C)
               geo verified ? (A) : (B)
                    ▼
     ValidationResult(model_input = one (1,3,256,256) float32 tensor, original_size, georeference, ...)
                    ▼
     inference.segment_probabilities  ◄── the only path to a model; raises InputNotValidatedError otherwise
       ├─ PyTorch (sigmoid, float32)
       └─ ONNX Runtime (same tensor, same sigmoid)
                    ▼
     threshold_to_masks (prob >= τ; nearest-neighbour upsample to original size)
                    ▼
     calculate_water_area_km2(full-resolution mask, ValidationResult, allow_nominal)
```

The app validates each input **once per content hash** (cached), stores probabilities per (input, confirmation, model, engine), and re-thresholds on the fly. Both tabs call the same function. A rejected input clears the prediction cache, and the metrics are not rendered.

## 5. Validation policy and user-facing states

| State | Condition | UI | Segmentation | Area |
|---|---|---|---|---|
| **A** | screened satellite + GeoTIFF with known model type, EPSG/units, finite non-degenerate transform, plausible pixel size | green: CRS and pixel size shown | yes | per-pixel ground area from the transform (projected: \|det\| × unit²; EPSG:3857: × cos²φ per row; geographic: spherical cell area, authalic R) |
| **B** | screened satellite (or byte-identical bundled sample), no usable georeferencing | amber: "georeferencing not verified" | yes | **Unavailable** by default; optional checkbox shows "≈ x km² (nominal)" with the note "NOMINAL APPROXIMATION, NOT A MEASUREMENT" |
| **C** | score in [0.25, 0.55), screener unavailable, or consumer-camera EXIF | amber: explains the missing evidence | only after the per-image confirmation checkbox; recorded as `DOMAIN_USER_CONFIRMED`, never as verification | as A/B |
| **D** | score < 0.25, or blank image | red: "This image does not appear to be supported satellite imagery. Upload a satellite/aerial remote-sensing image or use the provided Sentinel-2 sample." | blocked; no mask or metrics shown | — |
| **E** | empty, non-image content, truncated/corrupt, > 32 MB, < 32 px, > 4096² px, aspect outside 0.2–5, grayscale/single-band, 4+ unlabeled bands, implausible radiometry, > 50 % NaN | red, with the specific reason | blocked | — |

**Further rules:**
- **EXIF:** treated as supporting evidence only. A missing EXIF never causes rejection.
- **16-bit / float data:** converted with an explicit, labelled assumption (reflectance = DN/10000, or float × 255), shown as an advisory.
- **Brightness check:** images whose median brightness falls outside 7–64 / 255 (training tiles span 14.7–32.0) get an advisory. They are not rejected.
- **Separate status fields:**
  - domain: `domain_status`;
  - geospatial metadata: `geospatial_status`;
  - area method: `area_estimation_mode`, plus the per-call note.

## 6. Screening confusion matrix (full gate, 362 labelled images)

Details are in `SCREENER_CALIBRATION.md` and `gate_confusion.json`. Calibration covers 203 images and the held-out set 159, split by source.

| Held-out (n = 159) | Accept (A/B) | Needs confirmation (C) | Blocked (D/E) |
|---|---|---|---|
| Satellite / aerial (77) | 72 | 5 | **0** |
| Non-satellite (82) | **0** | 13 | 69 |

**All 362 images:** satellite 189 / 7 / 0; non-satellite 0 / 22 / 144.

- **False-accept rate (held out):** 0 / 82 (95 % upper bound ≈ 3.6 %).
- **False-reject rate (held out):** 0 / 77 (upper bound ≈ 3.9 %).

These rates come from a small corpus, and the screener family was chosen partly using held-out numbers. They are not a guarantee, and satellite detection is not perfect.

## 7. Tests

**Full suite:** **234 passed, 0 failed** in 65.6 s (`pytest_full_run_2026-11-30.txt`; macOS, Python 3.11.15, torch 2.14.1, `HF_HUB_OFFLINE=1` using the locally cached pinned files). The baseline was 166 passed and 11 failed.

**New file `tests/test_input_gate_acceptance.py`** (55 tests), mapped to the 18 requirements:

| # | Requirement | Test(s) |
|---|---|---|
| 1 | Sentinel-2 sample accepted | `test_01_*` |
| 2 | Satellite PNG/JPEG without georeferencing (11 tiles × 2 formats) | `test_02_*` |
| 3 | GeoTIFF accepted; CRS/transform read | `test_03_*`, `test_03b_*` (UI) |
| 4–7 | Flower photo, logo, WhatsApp re-encodes, screenshot, document rejected | `test_04_to_07_*` |
| 8–10 | Corrupt, unsupported, tiny or malformed images | `test_08_*`, `test_09_*`, `test_10_*` |
| 11 | Ambiguous input policy | `test_11_*`, `test_11b_*` (UI) |
| 12 | No model loaded after rejection; bypass refused | `test_12_*` |
| 13 | No stale prediction after a rejected upload (UI) | `test_13_*` |
| 14 | Sample checkbox uses the bundled sample (UI) | `test_14_*` |
| 15 | Upload takes precedence when sample is off (UI) | `test_15_*` |
| 16–17 | 4 models × PyTorch / ONNX | `test_16_17_*` |
| 18 | Threshold change keeps the input, re-thresholds without re-running (UI); monotone semantics | `test_18_*`, `test_18b_*` |

UI tests drive the real `app.py` with `streamlit.testing.v1.AppTest`.

**Changed expectations in existing tests,** each because the old expectation encoded a behaviour the task required us to remove:
- **Nominal area by default:** the area for unverified inputs (`0.8276 km²` for the sample) is now `None`. The opt-in nominal path is still asserted to give 0.8276.
- **Solid-colour and noise images:** these were previously pushed through with `validate=False`. The tests now use genuine tiles of the same sizes, and solid/noise inputs are asserted to be rejected.
- **Fake GeoTIFFs:** tests that set `img.tag_v2` on plain PIL images now use real GeoTIFF bytes. Two new cases were added: units unknown means not assumed to be metres, and US feet are converted.
- **CPU-vs-MPS masks:** these were asserted identical on a uniform image. On real imagery they are asserted to agree on ≥ 99.9 % of pixels, because MPS kernels differ numerically.
- **CLIP-specific threshold tests:** replaced by tests against the calibrated probe thresholds.

## 8. Eight-combination regression and PyTorch ↔ ONNX parity

Run with `scripts/verify_pytorch_onnx_parity.py` → `pytorch_onnx_parity.json`. It covered **108 genuine tiles** (54 val + 54 test), all passing the gate, with an identical input tensor for both engines and τ = 0.5. All 8 combinations ran on every tile. Environment: macOS arm64, onnxruntime 1.30.0.

| Model | Max \|Δp\| | Mean \|Δp\| | Mask agreement | Tiles with any mask difference | Median latency PyTorch / ONNX (ms) |
|---|---|---|---|---|---|
| FPN | 2.96e-5 | 7.4e-8 | 0.99999986 | 1 / 108 | 30.4 / 31.6 |
| UNet++ | 8.00e-5 | 6.5e-8 | 1.0 | 0 / 108 | 97.2 / 69.4 |
| DeepLabV3+ | 1.45e-5 | 5.9e-8 | 0.99999986 | 1 / 108 | 45.1 / 32.9 |
| SegFormer | 2.21e-6 | 1.4e-7 | 0.99999972 | 2 / 108 | 64.6 / 12.5 |

The disagreeing pixels sit within about 1e-5 of τ. These tiles come from two source scenes; dataset-wide parity on other imagery is not claimed.

## 9. Checkpoint SHA-256 verification

From `checkpoint_sha256_verification.json`. Each model's local file, registry value and LFS SHA-256 at HF revision `441a99034b36336c34d86c23cfe9c1a8114ca3a4` are identical:
- `fpn_best.pth`: `d21fa18c…`
- `unet_plusplus_best.pth`: `497e246e…`
- `deeplabv3_plus_best.pth`: `6c7c6dd4…`
- `segformer_best.pth`: `2c762a52…`

The screener encoder `smp-hub/resnet34.imagenet@7a57b34f…/model.safetensors` = `6549ccd4…` (remote LFS hash matches).

No checkpoint weights or architectures were modified, and no model was trained. The only fitted parameters are the 1,281 weights of the screening probe.

## 10. Deployment verification

**Verified live (2026-11-30, built-in browser):**
- https://ai-geovision.streamlit.app reports Git commit `23a1480` and HF revision `441a990`.
- FPN loads with SHA `d21fa18c…`.
- The bundled sample is shown as "Verified Project Sample … Calibrated ground truth available".
- A logo upload is **accepted** (the false acceptance is still live).

**Not done and not verified:**
- The fixed code has **not been deployed**. That would need a commit and a push to `main`, which needs your approval.
- So none of these are verified on the public deployment yet:
  - live blocking of photos and logos;
  - live ONNX behaviour;
  - live area policy;
  - live absence of uncaught exceptions;
  - cloud memory.

**Memory risk (measured locally on macOS; Linux RSS will differ):**

| Stage | Peak RSS |
|---|---|
| Imports | 367 MB |
| + screener encoder | +5 MB peak with the meta-device load; about +87 MB steady, measured before that change |
| + FPN | ≈ 890 MB |
| + all four models (comparison tab) | ≈ 1.67 GB |

The comparison flow loaded all four models before this change too, and it probably exceeds the documented 1 GB Community Cloud limit. Freeing models between comparisons, or restricting comparison on the cloud tier, is recommended before relying on it there.

**First cloud start** will download the screener encoder (about 87 MB, pinned and hash-checked). If the download fails, every non-sample upload falls back to STATE C (confirmation required). The app never auto-accepts in that case.

## 11. Files changed

| File | Why |
|---|---|
| `src/utils/image_decoding.py` (new) | Real-dtype decoding, resource limits, labelled radiometric conversion, brightness advisory |
| `src/utils/geotiff.py` (new) | GeoKey-based CRS and units, transform, per-row pixel area (projected / Web Mercator / geographic) |
| `src/utils/domain_screener.py` (new) | Pinned, hash-verified ResNet34 + calibrated probe; meta-device load; conservative fallback |
| `src/utils/assets/domain_probe_v1.json` (new) | Probe weights, thresholds, calibration summary |
| `src/utils/input_validator.py` | Gate orchestration, five states, separate status fields, area policy, no invented CRS, backward-compatible API |
| `src/inference.py` | Single enforced path (`ensure_validated`, `segment_probabilities`), full-resolution area, hash-bound ONNX export, bypass removed |
| `app.py` | Content-hash validation cache, per-input confirmation and nominal toggles, probability cache with re-thresholding, stale-output clearing, gated comparison tab, honest status texts |
| `requirements.txt` | + `tifffile` (about 1 MB, pure Python), + `safetensors` (already a transformers dependency) |
| `.streamlit/config.toml` | `maxUploadSize` 10 → 32 MB, matching the gate |
| `README.md` | Validation and area sections rewritten; limitations added |
| `scripts/calibrate_domain_screener.py`, `scripts/evaluate_validation_gate.py`, `scripts/verify_pytorch_onnx_parity.py`, `scripts/screening_corpus/*` (new) | Reproducible calibration, gate evaluation and parity |
| `tests/test_input_gate_acceptance.py` (new); 6 existing test files updated | See §7 |

## 12. Known limitations

1. **Small screening corpus.** The screener was calibrated on 362 images. Unusual imagery may land in C (or, rarely, be misclassified), especially:
   - drone, SAR or thermal imagery;
   - false-colour composites;
   - Google Earth / Planet imagery;
   - very large-scale views.
2. **Grayscale or panchromatic imagery is rejected (E).** The models need RGB.
3. **Unknown radiometric scaling.** The scaling of the training PNGs is undocumented. 16-bit / float conversion uses an *assumed* reflectance mapping, and contrast-stretched imagery (web-map screenshots) is out of the training distribution. Both are flagged, but predictions may be unreliable.
4. **Georeferencing checks are consistency checks only.** "Verified" georeferencing means internally consistent tags; coordinates are not checked against ground truth. EPSG codes outside the UTM families, 3857 and geographic CRSs, and without a units key, are treated as unverifiable rather than guessed.
5. **Model accuracy is unchanged** (see earlier audits: models trained on two source scenes; held-out test micro-IoU ≈ 0.43 for the best earlier checkpoint). The gate prevents misuse; it does not make predictions on accepted images more accurate.
6. **XSRF/CORS disabled.** `.streamlit/config.toml` has `enableXsrfProtection = false` and `enableCORS = false`. These were not changed, but they are worth revisiting for a public app.
7. **Deployment not yet verified** for the new code (§10).

---

# Addendum (same day): production runtime after the "over its resource limits" outage

## A1. Root cause of the outage
In the deployed `app.py` (`23a1480`), the comparison tab ran automatically whenever the sample checkbox was ticked, which is the default (`if comp_button or use_sample:`). Every page view therefore loaded and cached all four PyTorch models, plus a runtime-exported ONNX graph for the selected engine.

Measured locally, that flow peaks at about 1.7 GB. The Streamlit Community Cloud limit is about 1 GB, so the app was killed.

## A2. What changed
1. **Two served models.** These are the best two of the four on the project benchmark:
   - FPN-ResNet34 (test micro IoU 0.4624);
   - UNet++-ResNet34 (0.3623).

   DeepLabV3+ (0.3365) and SegFormer-B0 (0.2527) stay in the research code and benchmark only.
2. **One engine: ONNX Runtime, with no PyTorch in the serving process** (`src/serving.py`). PyTorch remains the offline reference engine (`src/inference.py`). The engine choice is based on evidence:
   - parity on 108 tiles: max |Δp| ≤ 8e-5, mask agreement ≥ 99.99999 %;
   - ONNX Runtime was equal (FPN) or faster (UNet++ 69 vs 97 ms; latency measured in the 8-combination run);
   - and only ONNX Runtime fits the memory budget.
3. **Screener feature extractor as ONNX too** (`domain_screener.onnx`). Its features match PyTorch within 1.3e-6, with 0 decision changes on 108 tiles.
4. **Hash-verified artifacts** (`src/serving_artifacts.json`, `src/utils/artifacts.py`). They are built by `scripts/export_serving_artifacts.py`.
5. **Slim `requirements.txt`** (no torch, transformers or smp). `requirements-dev.txt` holds the research and test stack.
   - CI gets a new job that installs only `requirements.txt` and imports the app.
   - The Dockerfile no longer installs PyTorch.
6. **Comparison runs only on button click.** Probabilities are cached per input and model; the threshold only re-thresholds.

## A3. Evidence

**Memory** (peak RSS, macOS arm64, torch not imported):

| Stage | Peak RSS |
|---|---|
| Imports | 135 MB |
| + gate and screener | 266 MB |
| + FPN | 387 MB |
| + UNet++ | **557 MB** |
| Maximum-size 4096×4096 upload | 726 MB |

Linux numbers on Streamlit Cloud will differ and have **not** been measured there.

**Exact benchmark reproduction through the production path** (`serving_runtime_verification.json`, `tests/test_serving.py`):
- FPN: TP/FP/FN/TN = 256,886 / 81,954 / 216,760 / 2,983,344.
- UNet++: 188,256 / 45,992 / 285,390 / 3,019,306.
- Both are identical to `reports/benchmark-results.csv`.

**Clean environment.** A fresh virtualenv with only `requirements.txt` (no torch installed; onnxruntime 1.32.0, Streamlit 1.67.0) reproduced the same counts.

**The real app served from that clean environment** worked when driven in a browser:
- the sample was segmented (12.63 % coverage, area shown as "N/A", with the reason);
- a "FLOWER SHOP" logo upload was blocked with the rejection message, and no mask or metrics were shown;
- "Run both models" produced both overlays, with mask IoU 0.500 between them (independently recomputed: 4,270 / 8,547).

**Full test suite:** see A5.

## A4. Not yet done — requires your approval
The ONNX artifacts are 93 MB, 104 MB and 85 MB. They are too large for GitHub (100 MB per-file limit) and exist only in `build/serving_artifacts/`, which is git-ignored.

Deployment needs:
1. **Upload** the three files to `safalya06/geovision-water-segmentation-models` under `serving/v1/`, and pin the resulting commit SHA in `src/serving_artifacts.json` → `hub.revision`. This is an external publish to your Hugging Face account.
2. **Commit and push** this branch, then merge it to `main`, so Streamlit Cloud redeploys. You may also need to **reboot** the app from the Streamlit Cloud dashboard to clear the over-capacity state.
3. After deployment, **verify live**: commit and revision in the sidebar, sample inference, logo rejection, a GeoTIFF upload, and no resource-limit page.

Until step 1 is done, a deployed build would show "Model unavailable", because the artifacts can't be resolved. It would not crash and would not fall back to unverified weights.

## A5. Final test run
`pytest tests/` (dev environment, `HF_HUB_OFFLINE=1`, local artifacts): **243 passed, 0 failed** in 72 s.
