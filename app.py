"""
GeoVision AI — Satellite Water Body Segmentation (Streamlit app).

Production runtime: ONNX Runtime only (no PyTorch in this process), two models:
FPN-ResNet34 (champion) and UNet++-ResNet34, the two best performers in the project benchmark.

Every input passes src/utils/input_validator.validate_satellite_input() once per content hash.
All inference goes through src/serving.segment_probabilities(), which refuses inputs that did not
pass the gate. Probabilities are cached per (input, model); the threshold slider only re-thresholds.
"""

import io
import os
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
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
    get_session,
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
    """(raw_bytes, filename, source) with source in {"sample", "upload", "none", "sample_missing"}.
    The sample checkbox wins when ticked; otherwise the current upload is used. Nothing is reused
    from a previous run."""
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
    overlay[water] = (0.5 * img_np[water] + 0.5 * np.array([0, 220, 255])).astype(np.uint8)
    return Image.fromarray(overlay)


DISPLAY_MAX_SIDE = 1024   # display images are capped; full resolution is used only for coverage / area


def display_size(original_size: Tuple[int, int]) -> Tuple[int, int]:
    w, h = original_size
    s = min(1.0, DISPLAY_MAX_SIDE / max(w, h))
    return max(1, round(w * s)), max(1, round(h * s))


def display_image(image: Image.Image) -> Image.Image:
    """Downscaled (<= DISPLAY_MAX_SIDE) percentile contrast stretch for DISPLAY only.
    Models always see the unstretched pixels; downscaling first bounds memory for large uploads."""
    small = image.convert("RGB").resize(display_size(image.size), Image.BILINEAR) if max(image.size) > DISPLAY_MAX_SIDE \
        else image.convert("RGB")
    a = np.asarray(small).astype(np.float32)
    valid = a[a.max(-1) > 0]
    if valid.size == 0:
        return small
    lo, hi = np.percentile(valid, [1, 99])
    return Image.fromarray(np.clip((a - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8))


def display_mask(probs: np.ndarray, threshold: float, size: Tuple[int, int]) -> Image.Image:
    """Mask at display size, from the 256x256 decision map with nearest-neighbour (same rule as the full-res mask)."""
    return Image.fromarray((probs >= threshold).astype(np.uint8) * 255, mode="L").resize(size, Image.NEAREST)


# -----------------------------------------------------------------------------
# Streamlit-specific state handling
# -----------------------------------------------------------------------------
if HAS_STREAMLIT:
    st.set_page_config(page_title="GeoVision AI — Water Body Segmentation", page_icon="🌊",
                       layout="wide", initial_sidebar_state="expanded")

    @st.cache_resource(show_spinner=False)
    def cached_session(model_name: str):
        return get_session(model_name)

    # cache_resource (not cache_data): returns the same object instead of unpickling a fresh copy of the
    # decoded image on every rerun; bounded to a few inputs to cap memory.
    @st.cache_resource(show_spinner=False, max_entries=4)
    def cached_validation(raw: bytes, filename: Optional[str], confirmed: bool) -> ValidationResult:
        return validate_satellite_input(raw_bytes=raw, filename=filename, operator_confirmed_exploratory=confirmed)


def _set_active_input(sha: Optional[str]) -> None:
    """Drop all cached predictions when the active input changes (or becomes none / rejected)."""
    if st.session_state.get("active_input_sha") != sha:
        st.session_state["active_input_sha"] = sha
        st.session_state["prob_cache"] = {}


def _on_new_upload() -> None:
    if st.session_state.get("uploader") is not None:
        st.session_state["use_sample"] = False


def _probabilities(val: ValidationResult, model_name: str) -> Tuple[np.ndarray, float]:
    key = (val.input_sha256, val.user_confirmed, model_name)
    cache = st.session_state.setdefault("prob_cache", {})
    if key not in cache:
        cached_session(model_name)                      # lazy: first use loads and hash-verifies the graph
        st.session_state.setdefault("loaded_models", set()).add(model_name)
        cache[key] = segment_probabilities(val, model_name)
    return cache[key]


def _area_display(val: ValidationResult, full_mask: np.ndarray, allow_nominal: bool) -> Tuple[str, str]:
    area, note = calculate_water_area_km2(full_mask, val, allow_nominal_approximation=allow_nominal)
    if area is None:
        return "N/A", note
    if val.is_geospatially_verified:
        return f"{area:.4f} km²", note
    return f"≈ {area:.4f} km² (nominal)", note


def _render_validation_status(val: ValidationResult) -> bool:
    """Show the gate decision. Returns whether the nominal-area approximation is switched on."""
    sha12 = val.input_sha256[:12] if val.input_sha256 else "none"
    nominal = False
    if val.state == ValidationState.STATE_A_VERIFIED_GEOSPATIAL:
        sx, sy = val.pixel_scale_m
        st.success(f"🌐 **Satellite-domain image with embedded georeferencing.** CRS `{val.crs_info}` · pixel ≈ "
                   f"`{sx:.3g} m × {sy:.3g} m`. Area is computed from the GeoTIFF transform (tags are checked for "
                   "internal consistency, not against ground truth).")
    elif val.state == ValidationState.STATE_B_UNVERIFIED_GEOSPATIAL:
        if val.domain_status == DomainStatus.DOMAIN_PROJECT_SAMPLE:
            st.info(f"🛰️ **Bundled Sentinel-2 sample** (`{val.metadata.get('project_sample_name')}`). "
                    "It has no georeferencing, so water area is not measured.")
        else:
            st.warning(f"⚠️ **Satellite-like image, georeferencing not verified** (screening score "
                       f"{val.semantic_score:.2f}). Segmentation runs; water **area is unavailable** because the file "
                       "has no usable CRS / pixel-size tags.")
        nominal = st.checkbox("Show a nominal area approximation assuming 10 m pixels (not a measurement)",
                              value=False, key=f"nominal_{sha12}")
    elif val.state == ValidationState.STATE_C_AMBIGUOUS_INPUT:
        st.warning(f"🟡 **Ambiguous input — not confirmed as satellite imagery.** {val.rejection_reason}")
        confirm = st.checkbox("I know this is a satellite / aerial image: process it as an exploratory, unverified "
                              "upload", value=False, key=f"confirm_{sha12}")
        if confirm:
            st.caption("Processing on your confirmation. This is recorded as user confirmation, not verification.")
            if not val.is_geospatially_verified:
                nominal = st.checkbox("Show a nominal area approximation assuming 10 m pixels (not a measurement)",
                                      value=False, key=f"nominal_{sha12}")
    elif val.state == ValidationState.STATE_D_NON_SATELLITE:
        st.error(f"🛑 **{REJECTION_MESSAGE}**")
        st.caption(f"Reason: {val.rejection_reason}")
    else:
        st.error(f"❌ **Invalid or unsupported image:** {val.rejection_reason}")
    if val.state in (ValidationState.STATE_A_VERIFIED_GEOSPATIAL, ValidationState.STATE_B_UNVERIFIED_GEOSPATIAL,
                     ValidationState.STATE_C_AMBIGUOUS_INPUT):
        for adv in val.advisories:
            st.caption(f"ℹ️ {adv}")
    return nominal


def _render_prediction(val: ValidationResult, model_name: str, threshold: float, allow_nominal: bool,
                       gt_mask: Optional[Image.Image]) -> None:
    probs, latency = st.session_state["prob_cache"][(val.input_sha256, val.user_confirmed, model_name)]
    _, full = threshold_to_masks(probs, threshold, val.original_size)       # full resolution: coverage and area only
    area_str, area_note = _area_display(val, full, allow_nominal)
    coverage = float(full.mean() * 100)
    del full
    m1, m2, m3 = st.columns(3)
    m1.metric("Predicted water coverage", f"{coverage:.2f}%")
    m2.metric("Water area", area_str, help=area_note)
    m3.metric("Inference latency", f"{latency:.1f} ms", help=ENGINE_NAME)
    st.caption(f"**Model:** {served_models()[model_name]['display_name']} · **Engine:** {ENGINE_NAME} · "
               f"**Area basis:** {area_note}")
    shown = display_image(val.clean_image)
    mask_img = display_mask(probs, threshold, shown.size)
    cols = st.columns(4 if gt_mask is not None else 3)
    cols[0].image(shown, caption="Input (contrast-stretched for display only)", use_container_width=True)
    i = 1
    if gt_mask is not None:
        cols[1].image(gt_mask, caption="Ground-truth mask (dataset label)", use_container_width=True)
        i = 2
    cols[i].image(mask_img, caption=f"Predicted mask (τ = {threshold:.2f})", use_container_width=True)
    cols[i + 1].image(create_overlay(shown, mask_img), caption="Overlay (cyan = water)", use_container_width=True)


# -----------------------------------------------------------------------------
# Main dashboard
# -----------------------------------------------------------------------------
def main():
    if not HAS_STREAMLIT:
        print("Streamlit is not installed. Run `pip install streamlit`.")
        return
    models = served_models()

    st.title("🛰️ GeoVision AI — Satellite Water Body Segmentation")
    st.markdown("Surface-water segmentation of RGB Sentinel-2 imagery. Uploads are screened before any model runs.")

    # ---------------- sidebar ----------------
    st.sidebar.title("⚙️ Controls")
    model_choice = CHAMPION                                   # one production model; no model switching
    threshold = st.sidebar.slider("Water probability threshold (τ)", 0.10, 0.90, float(models[CHAMPION]["threshold"]), 0.05,
                                  help="Pixels with water probability ≥ τ are water. Changing τ re-thresholds the "
                                       "stored probabilities; it does not re-run validation or inference.")
    # Models are NOT loaded here: a model is loaded (and hash-verified) only when inference is requested.
    art = manifest()["artifacts"][models[model_choice]["artifact"]]
    loaded = st.session_state.get("loaded_models", set())
    st.sidebar.info(f"**{models[model_choice]['display_name']}**\n\n• Engine: {ENGINE_NAME}\n"
                    f"• Artifact: `{art['file']}` ({art['bytes'] / 1e6:.1f} MB)\n• SHA-256: `{art['sha256'][:16]}…`\n"
                    f"• Status: {'loaded and hash-verified' if model_choice in loaded else 'loads on first run'}")
    st.sidebar.caption(f"📦 Git `{get_current_git_commit()}` · artifacts `{manifest()['version']}`")

    # ---------------- input ----------------
    st.subheader("Input image")
    st.session_state.setdefault("use_sample", True)
    c_up, c_sample = st.columns([2, 1])
    with c_up:
        uploaded = st.file_uploader("Upload a satellite / aerial image (PNG, JPEG, TIFF / GeoTIFF; max 32 MB)",
                                    type=["png", "jpg", "jpeg", "tif", "tiff"], key="uploader", on_change=_on_new_upload)
    with c_sample:
        use_sample = st.checkbox(f"Use bundled Sentinel-2 sample (`{SAMPLE_IMAGE.name}`)", key="use_sample")

    raw, filename, source = resolve_input_source(use_sample, uploaded.name if uploaded else None,
                                                 uploaded.getvalue() if uploaded else None)
    val: Optional[ValidationResult] = None
    allow_nominal = False
    if source == "sample_missing":
        st.error("The bundled sample image is missing from this deployment.")
    if raw is not None:
        st.caption(f"Input: **{'bundled sample' if source == 'sample' else 'uploaded file'}** `{filename}`")
        try:
            first = cached_validation(raw, filename, False)
            confirmed = (first.state == ValidationState.STATE_C_AMBIGUOUS_INPUT and
                         bool(st.session_state.get(f"confirm_{first.input_sha256[:12]}", False)))
            val = cached_validation(raw, filename, True) if confirmed else first
            allow_nominal = _render_validation_status(val)
        except Exception as e:  # never hide a validator failure behind a success message
            st.error(f"❌ Validation failed unexpectedly ({type(e).__name__}): {e}")
            val = None
    _set_active_input(val.input_sha256 if (val and val.is_valid_for_segmentation) else None)
    gt_mask = Image.open(SAMPLE_MASK).convert("L") if (source == "sample" and SAMPLE_MASK.exists()) else None

    tab_seg, tab_eval, tab_bench, tab_about = st.tabs(
        ["🚀 Segmentation", "🎯 Evaluate against a reference mask", "📈 Benchmark", "ℹ️ Method & limitations"])

    with tab_seg:
        if val is None:
            st.info("Upload an image or tick the bundled sample to begin.")
        elif not val.is_valid_for_segmentation:
            st.warning("Inference blocked: the input did not pass validation. No mask or coverage is shown.")
        else:
            key = (val.input_sha256, val.user_confirmed, model_choice)
            if st.button("Run water segmentation", type="primary"):
                try:
                    with st.spinner(f"Running {models[model_choice]['display_name']}..."):
                        _probabilities(val, model_choice)
                except InputNotValidatedError as e:
                    st.error(f"Inference blocked: {e}")
                except ArtifactError as e:
                    st.error(f"❌ Model unavailable — no unverified fallback is used. {e}")
                except Exception as e:
                    st.error(f"❌ Inference error ({type(e).__name__}): {e}")
            if key in st.session_state["prob_cache"]:
                _render_prediction(val, model_choice, threshold, allow_nominal, gt_mask)
            else:
                st.info("Press **Run water segmentation** to segment this image.")

    with tab_eval:
        st.markdown("Compare the prediction with a ground-truth water mask (white/≥128 = water) of the **same size** as the "
                    "input. The bundled sample's own dataset mask is used automatically.")
        ref_file = st.file_uploader("Optional reference mask (PNG)", type=["png"], key="ref_mask")
        key = (val.input_sha256, val.user_confirmed, model_choice) if val else None
        if val is None or not val.is_valid_for_segmentation:
            st.warning("Provide an input that passes validation first.")
        elif key not in st.session_state.get("prob_cache", {}):
            st.info("Run the segmentation first (Segmentation tab).")
        else:
            ref = None
            try:
                if ref_file is not None:
                    ref = np.asarray(Image.open(io.BytesIO(ref_file.getvalue())).convert("L")) >= 128
                elif gt_mask is not None:
                    ref = np.asarray(gt_mask) >= 128
            except Exception as e:
                st.error(f"Could not read the reference mask ({type(e).__name__}): {e}")
            if ref is None:
                st.info("Upload a reference mask to compute accuracy metrics for this image.")
            elif ref.shape != (val.original_size[1], val.original_size[0]):
                st.error(f"Reference mask is {ref.shape[1]}×{ref.shape[0]} but the input is "
                         f"{val.original_size[0]}×{val.original_size[1]}; sizes must match.")
            else:
                probs, _ = st.session_state["prob_cache"][key]
                _, full = threshold_to_masks(probs, threshold, val.original_size)
                m = mask_metrics(full.astype(bool), ref)
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Water IoU", fmt(m["iou"])); c2.metric("Dice / F1", fmt(m["dice"]))
                c3.metric("Precision", fmt(m["precision"])); c4.metric("Recall", fmt(m["recall"]))
                st.dataframe(pd.DataFrame([{"TP": m["tp"], "FP": m["fp"], "FN": m["fn"], "TN": m["tn"],
                                            "Pixel accuracy": fmt(m["pixel_accuracy"]), "τ": threshold}]),
                             use_container_width=True, hide_index=True)
                st.caption("Single-image metrics. Pixel accuracy is dominated by background pixels and is not a "
                           "measure of water-segmentation quality on its own.")

    with tab_bench:
        st.markdown("Water-class metrics on the project's 54-tile test split at τ = 0.50 "
                    "(micro = pooled over all test pixels).")
        st.dataframe(pd.DataFrame([{"Model": models[m]["display_name"], **models[m]["test_metrics_tau_0_5"]}
                                   for m in models]), use_container_width=True, hide_index=True)
        st.caption(manifest().get("metrics_note", ""))

    with tab_about:
        st.markdown(
            """
            **Model.** One production model: FPN-ResNet34 (Focal Tversky loss), the best of four
            architectures on the project benchmark, served as a hash-verified ONNX graph with ONNX Runtime
            (CPU). PyTorch is the offline reference engine; the served graph matches it on 108 genuine tiles
            (max probability difference < 1e-4). Research comparisons (FPN, UNet, UNet++, DeepLabV3+, losses,
            augmentations) on leak-free spatial validation are documented in `research/reports/`.

            **Preprocessing (identical to training).** Decode the real sample type → 8-bit RGB → bilinear
            resize to 256×256 → divide by 255 → NCHW float32. The mask is thresholded at τ and resized back
            to the input size with nearest-neighbour; coverage and area use that full-resolution mask.

            **Input gate.** A: satellite-like + consistent GeoTIFF georeferencing (area from the transform);
            B: satellite-like, no georeferencing (area unavailable unless the labelled nominal approximation
            is switched on); C: ambiguous (runs only after explicit confirmation); D: non-satellite (blocked);
            E: invalid / unsupported (blocked). Screening is a calibrated classifier and can be wrong.

            **Limitations.** Models were trained on dark 8-bit Sentinel-2 RGB exports from two source regions;
            accuracy on other regions, sensors or radiometric scalings is lower than the benchmark suggests.
            The benchmark test split is a single scene.
            """
        )


if __name__ == "__main__":
    main()
