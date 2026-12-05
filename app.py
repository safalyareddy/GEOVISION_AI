"""
GeoVision AI — Satellite Water Body Segmentation (Streamlit app).

One production model: FPN-ResNet34 (E00 / EXP06 production champion), served as a SHA-256-verified ONNX graph with
ONNX Runtime (CPUExecutionProvider) ONLY. The app never imports PyTorch; if the verified ONNX artifact is unavailable it
shows an error instead of running anything else. (src.serving.segment_with_fallback, the PyTorch fallback, is an
offline/developer utility and is not used here.) Users never choose a model, engine or threshold.

Every input passes src/utils/input_validator.validate_satellite_input() once per content hash; inference goes through
src/serving.segment_probabilities(), which refuses inputs that did not pass the gate. The decision threshold is the
verified production threshold from src/serving_artifacts.json (0.5) and is not user-adjustable.

Water AREA is reported only when the file carries verified georeferencing (GeoTIFF CRS + pixel scale). Otherwise the
app reports pixel-based coverage and water pixels, and area is "unavailable" — no nominal pixel size is assumed.
"""

import gc
import io
import os
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from PIL import Image

try:
    import streamlit as st
    HAS_STREAMLIT = True
except ImportError:
    HAS_STREAMLIT = False

from src.utils.input_validator import (
    validate_satellite_input,
    calculate_water_area_km2,
    ValidationResult,
    ValidationState,
    DomainStatus,
    REJECTION_MESSAGE,
)
from src.utils.artifacts import ArtifactError, manifest
from src.serving import (
    ENGINE_NAME,
    InputNotValidatedError,
    segment_probabilities,
    served_models,
    threshold_to_masks,
)

APP_ROOT = Path(__file__).resolve().parent
SAMPLE_IMAGE = APP_ROOT / "assets" / "demo" / "patch_0047.png"
SAMPLE_MASK = APP_ROOT / "assets" / "demo" / "patch_0047_mask.png"
CHAMPION = "fpn"


def get_current_git_commit() -> str:
    """Commit SHA from the environment or local git; 'unknown' when neither is available."""
    for env_k in ("GEOVISION_COMMIT_SHA", "GIT_COMMIT_SHA", "COMMIT_SHA"):
        val = os.getenv(env_k)
        if val and val.strip():
            return val.strip()[:7]
    try:
        import subprocess
        res = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                             timeout=2, cwd=str(APP_ROOT))
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip()
    except Exception:
        pass
    return "unknown"


# -----------------------------------------------------------------------------
# Pure helpers (unit-tested without a browser)
# -----------------------------------------------------------------------------
def resolve_input_source(use_sample: bool, uploaded_name: Optional[str], uploaded_bytes: Optional[bytes],
                         sample_path: Path = SAMPLE_IMAGE) -> Tuple[Optional[bytes], Optional[str], str]:
    """(raw_bytes, filename, source) with source in {"sample", "upload", "none", "sample_missing"}."""
    if use_sample:
        if sample_path.exists():
            return sample_path.read_bytes(), sample_path.name, "sample"
        return None, None, "sample_missing"
    if uploaded_bytes:
        return uploaded_bytes, uploaded_name, "upload"
    return None, None, "none"


def mask_metrics(pred: np.ndarray, ref: np.ndarray) -> dict:
    """Water-class confusion counts and metrics for boolean masks of equal shape (undefined -> None)."""
    tp = int((pred & ref).sum()); fp = int((pred & ~ref).sum()); fn = int((~pred & ref).sum()); tn = int(pred.size - tp - fp - fn)
    d = lambda a, b: a / b if b else None
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "iou": d(tp, tp + fp + fn), "dice": d(2 * tp, 2 * tp + fp + fn),
            "precision": d(tp, tp + fp), "recall": d(tp, tp + fn), "pixel_accuracy": d(tp + tn, pred.size)}


def fmt(x) -> str:
    return "undefined" if x is None else f"{x:.4f}"


def create_overlay(image: Image.Image, mask_img: Image.Image) -> Image.Image:
    """Cyan overlay of predicted water on the image (mask must match the image size)."""
    img_np = np.array(image.convert("RGB"))
    water = np.array(mask_img) > 127
    overlay = img_np.copy()
    overlay[water] = (np.float32(0.5) * img_np[water] + np.float32(0.5) * np.array([0, 220, 255], dtype=np.float32)).astype(np.uint8)
    return Image.fromarray(overlay)


DISPLAY_MAX_SIDE = 1024   # display images are capped; full resolution is used for coverage, area and downloads


def display_size(original_size: Tuple[int, int]) -> Tuple[int, int]:
    w, h = original_size
    s = min(1.0, DISPLAY_MAX_SIDE / max(w, h))
    return max(1, round(w * s)), max(1, round(h * s))


def display_image(image: Image.Image) -> Image.Image:
    """Downscaled (<= DISPLAY_MAX_SIDE) percentile contrast stretch for DISPLAY only; the model never sees it."""
    small = image.convert("RGB").resize(display_size(image.size), Image.BILINEAR) if max(image.size) > DISPLAY_MAX_SIDE \
        else image.convert("RGB")
    a = np.asarray(small).astype(np.float32)
    valid = a[a.max(-1) > 0]
    if valid.size == 0:
        return small
    lo, hi = np.percentile(valid, [1, 99])
    return Image.fromarray(np.clip((a - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8))


def display_mask(probs: np.ndarray, threshold: float, size: Tuple[int, int]) -> Image.Image:
    """Mask at display size from the 256x256 decision map (nearest-neighbour, same rule as the full-res mask)."""
    return Image.fromarray((probs >= threshold).astype(np.uint8) * 255, mode="L").resize(size, Image.NEAREST)


def png_bytes(img: Image.Image) -> bytes:
    b = io.BytesIO(); img.save(b, format="PNG"); return b.getvalue()


def provenance_label(val: ValidationResult) -> str:
    if val.domain_status == DomainStatus.DOMAIN_PROJECT_SAMPLE:
        return f"Bundled project dataset tile ({val.metadata.get('project_sample_name')}, Sentinel-2 RGB, scene R2)"
    return "User-provided image — provenance not independently verified"


def metadata_rows(val: ValidationResult) -> list:
    """(question, answer) rows for the 'Image Metadata & Measurement Assumptions' expander. Facts only."""
    md = val.metadata
    geo = val.georeference
    verified = bool(geo is not None and geo.is_verified)
    if verified:
        kind = "Georeferenced raster (GeoTIFF with internally consistent CRS and pixel scale)"
    elif md.get("georeference_status") not in (None, "ABSENT"):
        kind = "Raster with incomplete or inconsistent georeferencing tags (not used for measurement)"
    else:
        kind = "Ordinary RGB image without georeferencing"
    sx = sy = None
    if val.pixel_scale_m:
        sx, sy = val.pixel_scale_m
    rows = [
        ("Provenance", provenance_label(val)),
        ("Image type", kind),
        ("File format / size", f"{md.get('format')} · {md.get('width')} × {md.get('height')} px · "
                               f"{md.get('source_bands')} band(s) {md.get('source_dtype')}"),
        ("Geospatial metadata detected", "Yes" if md.get("georeference_status") not in (None, "ABSENT") else "No"),
        ("CRS available", val.crs_info if verified and val.crs_info else "No"),
        ("Pixel resolution (GSD) verified", f"Yes — {sx:.3g} m × {sy:.3g} m (from the file's tags)" if verified and sx else "No"),
        ("Area calculation supported", "Yes — from the embedded transform" if verified else
                                       "No — no verified pixel scale; coverage is reported as a percentage of pixels"),
        ("Nominal assumptions used", "None. No pixel size is assumed for images without verified georeferencing."),
        ("Radiometric conversion", md.get("radiometric_conversion") or "none"),
        ("Satellite-domain screening", (f"score {float(md['semantic_score']):.2f} ({md.get('screening_decision')}) — a "
                                        "calibrated classifier, not proof of provenance") if md.get("semantic_score") else
                                       ("not screened (bundled dataset tile identified by SHA-256)" if
                                        val.domain_status == DomainStatus.DOMAIN_PROJECT_SAMPLE else "not screened")),
    ]
    if verified and md.get("georeference_reason"):
        rows.append(("Georeference check", md["georeference_reason"]))
    return rows


# -----------------------------------------------------------------------------
# Streamlit-specific state handling
# -----------------------------------------------------------------------------
if HAS_STREAMLIT:
    st.set_page_config(page_title="GeoVision AI — Water Body Segmentation", page_icon="🌊",
                       layout="wide", initial_sidebar_state="expanded")

    @st.cache_resource(show_spinner=False, max_entries=2)
    def cached_validation(raw: bytes, filename: Optional[str], confirmed: bool) -> ValidationResult:
        return validate_satellite_input(raw_bytes=raw, filename=filename, operator_confirmed_exploratory=confirmed)


def _set_active_input(sha: Optional[str]) -> None:
    """Drop all cached predictions when the active input changes (or becomes none / rejected)."""
    if st.session_state.get("active_input_sha") != sha:
        st.session_state["active_input_sha"] = sha
        st.session_state["prob_cache"] = {}
        gc.collect()


def _on_new_upload() -> None:
    if st.session_state.get("uploader") is not None:
        st.session_state["use_sample"] = False


def _key(val: ValidationResult) -> tuple:
    return (val.input_sha256, val.user_confirmed)


def _predict(val: ValidationResult) -> Tuple[np.ndarray, float, str]:
    """Run the production model once per validated input: (probabilities, measured latency ms, engine used)."""
    cache = st.session_state.setdefault("prob_cache", {})
    if _key(val) not in cache:
        probs, latency = segment_probabilities(val, CHAMPION)          # ONNX Runtime, hash-verified graph
        cache[_key(val)] = (probs, latency, ENGINE_NAME)
        st.session_state["model_loaded"] = True
    return cache[_key(val)]


def _render_metadata(val: ValidationResult) -> None:
    with st.expander("Image Metadata & Measurement Assumptions", expanded=False):
        st.table({"Item": [r[0] for r in metadata_rows(val)], "Value": [r[1] for r in metadata_rows(val)]})
        for adv in val.advisories:
            st.caption(f"ℹ️ {adv}")


def _render_result(val: ValidationResult, filename: str, source: str) -> None:
    thr = float(served_models()[CHAMPION]["threshold"])
    probs, latency, engine = st.session_state["prob_cache"][_key(val)]
    _, full = threshold_to_masks(probs, thr, val.original_size)          # original resolution
    water_px = int(full.sum()); total_px = int(full.size)
    coverage = 100.0 * water_px / total_px
    area, area_note = calculate_water_area_km2(full, val, allow_nominal_approximation=False)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Predicted water coverage", f"{coverage:.2f}%", help="Share of image pixels classified as water.")
    c2.metric("Water pixels detected", f"{water_px:,} px", help=f"{water_px:,} of {total_px:,} image pixels.")
    c3.metric("Inference latency (measured)", f"{latency:.1f} ms", help=f"This run, model forward pass only. Engine: {engine}")
    c4.metric("Water area", f"{area:.4f} km²" if area is not None else "Unavailable", help=area_note)
    st.caption(f"Engine used: {engine} · threshold τ = {thr:.2f} (fixed production value) · "
               f"probability range {float(probs.min()):.3f}–{float(probs.max()):.3f}")
    bright = [a for a in val.advisories if "brightness" in a.lower()]
    if bright:
        st.warning("This image is brighter than the imagery the model was trained on, and the model is known to "
                   "under-detect water on such images (on a contrast-stretched validation tile it found 0.04 % water "
                   "where the label has 58 %). Treat a low or zero coverage here as unreliable, not as 'no water'.")

    shown = display_image(val.clean_image)
    mask_disp = display_mask(probs, thr, shown.size)
    overlay_disp = create_overlay(shown, mask_disp)
    i1, i2, i3 = st.columns(3)
    i1.image(shown, caption="Original image (contrast-stretched for display only)", width="stretch")
    i2.image(mask_disp, caption=f"Predicted segmentation mask (white = water, τ = {thr:.2f})", width="stretch")
    i3.image(overlay_disp, caption="Overlay (cyan = predicted water)", width="stretch")

    stem = Path(filename or "image").stem
    full_mask_img = Image.fromarray(full * 255 if full.dtype == np.uint8 else full.astype(np.uint8) * 255, mode="L")
    d1, d2 = st.columns(2)
    d1.download_button("Download mask (PNG, original resolution)", png_bytes(full_mask_img),
                       file_name=f"{stem}_water_mask.png", mime="image/png")
    d2.download_button("Download overlay (PNG, display resolution)", png_bytes(overlay_disp),
                       file_name=f"{stem}_overlay.png", mime="image/png")

    if source == "sample" and SAMPLE_MASK.exists():
        ref = np.asarray(Image.open(SAMPLE_MASK).convert("L")) >= 128
        if ref.shape == full.shape:
            with st.expander("Bundled tile: compare with its dataset label", expanded=False):
                mm = mask_metrics(full.astype(bool), ref)
                e1, e2, e3, e4 = st.columns(4)
                e1.metric("Water IoU", fmt(mm["iou"])); e2.metric("Dice / F1", fmt(mm["dice"]))
                e3.metric("Precision", fmt(mm["precision"])); e4.metric("Recall", fmt(mm["recall"]))
                st.caption("Single-tile check against the dataset mask (which was rasterised from a river shapefile).")


def _render_performance() -> None:
    m = served_models()[CHAMPION]
    cv, r2 = m["cv_4fold_spatial_tau_0_5"], m["r2_evaluation_tau_0_5"]
    with st.expander("Verified model performance", expanded=False):
        a, b = st.columns(2)
        with a:
            st.markdown("**Four-fold spatial cross-validation** (training recipe, scene R1)")
            st.table({"Metric": ["Micro-IoU", "Micro-Dice", "Precision", "Recall"],
                      "Mean ± SD over 4 folds": [cv["micro_iou"], cv["micro_dice"], cv["precision"], cv["recall"]]})
            st.caption(cv["note"])
        with b:
            st.markdown("**R2 evaluation** (production checkpoint, scene R2, 54 tiles)")
            st.table({"Metric": ["Accuracy", "Precision", "Recall", "Micro-Dice", "Micro-IoU"],
                      "Value": [f"{r2['pixel_accuracy']:.2%}", f"{r2['precision']:.2%}", f"{r2['recall']:.2%}",
                                f"{r2['micro_dice']:.4f}", f"{r2['micro_iou']:.4f}"]})
            st.caption(r2["note"] + " Pixel accuracy is dominated by land pixels (an all-land prediction scores 86.6 %) "
                       "and is not a measure of water-segmentation quality.")
        st.caption("The two evaluations use different data and protocols and are not combined.")


def _render_methodology() -> None:
    with st.expander("Methodology and limitations", expanded=False):
        st.markdown(
            """
            **Model.** FPN with a ResNet34 encoder, Focal Tversky loss, trained on 8-bit Sentinel-2 RGB tiles.
            Served as a SHA-256-verified ONNX graph with ONNX Runtime on CPU (no PyTorch in the app). The graph was
            exported from the verified PyTorch checkpoint and matches it (max probability difference < 1e-4).

            **Preprocessing (identical to training).** Decode → 8-bit RGB → bilinear resize to 256 × 256 → divide by
            255. The predicted mask (probability ≥ 0.5) is resized back to the input size (nearest neighbour).

            **Coverage and area.** Coverage is the share of pixels predicted as water. Area in km² is shown only for
            GeoTIFFs with internally consistent CRS and pixel-scale tags; it is not survey-grade.

            **Limitations.**
            - Training data: two scenes of 8-bit RGB exports. The masks were rasterised from a river shapefile
              (Kaggle *water-bodies-in-satellite-imagery*, CC BY-SA 4.0), not drawn on these images, so boundaries
              are approximate.
            - Brightness: the model expects dark, unstretched exports. Bright or contrast-stretched imagery (web
              maps, screenshots) is largely outside its training range and water is under-detected.
            - RGB only: no near-infrared, so sand, wet soil and shadows can be confused with water.
            - Thin channels (< ~5 px) and small water bodies are often missed.
            - The input screen is a calibrated classifier and can be wrong.
            """
        )


# -----------------------------------------------------------------------------
# Main dashboard
# -----------------------------------------------------------------------------
def main():
    if not HAS_STREAMLIT:
        print("Streamlit is not installed. Run `pip install streamlit`.")
        return
    m = served_models()[CHAMPION]
    art = manifest()["artifacts"][m["artifact"]]
    st.session_state.setdefault("prob_cache", {})

    st.title("🛰️ GeoVision AI — Satellite Water Body Segmentation")
    st.markdown("Surface-water segmentation of RGB satellite imagery with one verified production model.")

    st.sidebar.title("Production model")
    st.sidebar.markdown(
        f"**{m['display_name']}** (E00 production champion)\n\n"
        f"- Engine: ONNX Runtime · CPUExecutionProvider\n"
        f"- Artifact: `{art['file']}` ({art['bytes'] / 1e6:.1f} MB)\n"
        f"- SHA-256: `{art['sha256'][:16]}…` (checked before loading)\n"
        f"- Exported from: `fpn_best.pth` `{art['provenance'].split('sha256 ')[-1][:16]}…`\n"
        f"- Threshold: τ = {float(m['threshold']):.2f} (fixed)")
    status_slot = st.sidebar.empty()                      # filled at the end of the run, after any inference
    st.sidebar.caption(f"Git `{get_current_git_commit()}` · artifacts `{manifest()['version']}`")

    st.subheader("Satellite image upload")
    st.session_state.setdefault("use_sample", True)
    c_up, c_sample = st.columns([2, 1])
    with c_up:
        uploaded = st.file_uploader("Upload an image (PNG, JPEG, TIFF / GeoTIFF; max 32 MB)",
                                    type=["png", "jpg", "jpeg", "tif", "tiff"], key="uploader", on_change=_on_new_upload)
    with c_sample:
        st.checkbox(f"Use bundled dataset tile (`{SAMPLE_IMAGE.name}`)", key="use_sample")

    raw, filename, source = resolve_input_source(st.session_state["use_sample"], uploaded.name if uploaded else None,
                                                 uploaded.getvalue() if uploaded else None)
    if source == "sample_missing":
        st.error("The bundled sample image is missing from this deployment.")
    val: Optional[ValidationResult] = None
    if raw is not None:
        try:
            first = cached_validation(raw, filename, False)
            confirmed = (first.state == ValidationState.STATE_C_AMBIGUOUS_INPUT and
                         bool(st.session_state.get(f"confirm_{first.input_sha256[:12]}", False)))
            val = cached_validation(raw, filename, True) if confirmed else first
        except Exception as e:  # never hide a validator failure
            st.error(f"❌ Image could not be read ({type(e).__name__}): {e}")

    if val is not None:
        st.caption(f"Input: `{filename}` · {provenance_label(val)}")
        if val.state == ValidationState.STATE_C_AMBIGUOUS_INPUT:
            st.warning(f"This image was not recognised as satellite or aerial imagery. {val.rejection_reason}")
            st.checkbox("This is a satellite / aerial image — run segmentation anyway (recorded as your confirmation, "
                        "not as verification)", value=False, key=f"confirm_{val.input_sha256[:12]}")
        elif val.state == ValidationState.STATE_D_NON_SATELLITE:
            st.error(f"🛑 {REJECTION_MESSAGE}")
            st.caption(f"Reason: {val.rejection_reason}")
        elif val.state == ValidationState.STATE_E_INVALID_IMAGE:
            st.error(f"❌ Unsupported image: {val.rejection_reason}")
        if val.state != ValidationState.STATE_E_INVALID_IMAGE:
            _render_metadata(val)
    _set_active_input(val.input_sha256 if (val is not None and val.is_valid_for_segmentation) else None)
    if val is not None and val.is_valid_for_segmentation:
        if st.button("Run water segmentation", type="primary"):
            try:
                with st.spinner("Running water segmentation…"):
                    _predict(val)
            except InputNotValidatedError as e:
                st.error(f"Inference blocked: {e}")
            except ArtifactError as e:
                st.error(f"❌ Model unavailable — no unverified model is used. {e}")
            except Exception as e:
                st.error(f"❌ Inference error ({type(e).__name__}): {e}")
        if _key(val) in st.session_state["prob_cache"]:
            _render_result(val, filename, source)
        else:
            st.info("Press **Run water segmentation** to segment this image.")
    elif val is None and source == "none":
        st.info("Upload an image or tick the bundled dataset tile to begin.")

    st.divider()
    _render_performance()
    _render_methodology()
    status_slot.markdown(f"- Status: {'loaded and hash-verified' if st.session_state.get('model_loaded') else 'loads when you press Run'}")


if __name__ == "__main__":
    main()
