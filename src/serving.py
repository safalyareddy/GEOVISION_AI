"""
GeoVision AI — Production serving runtime (ONNX Runtime, no PyTorch).

Serves the two best-performing models from the project benchmark (see src/serving_artifacts.json):
  - fpn            FPN-ResNet34 (champion)
  - unet_plusplus  UNet++-ResNet34

Every call goes through ensure_validated(): only a ValidationResult that passed the input gate
(src/utils/input_validator.py) can reach a model. Both models consume the identical
ValidationResult.model_input tensor (RGB/255, bilinear 256x256, NCHW float32), the same
preprocessing the models were trained with. PyTorch remains the offline reference engine
(src/inference.py) used for export and parity testing.
"""

from __future__ import annotations

import json
import threading
import time
from typing import Any, Dict, Optional, Tuple

import numpy as np
from PIL import Image

from src.utils.artifacts import ArtifactError, manifest, resolve
from src.utils.input_validator import ValidationResult, calculate_water_area_km2

ENGINE_NAME = "ONNX Runtime (CPU)"
_lock = threading.Lock()
_sessions: Dict[str, Any] = {}


class InputNotValidatedError(ValueError):
    """Raised when inference is requested for an input that did not pass the validation gate."""


def served_models() -> Dict[str, dict]:
    return manifest()["models"]


def ensure_validated(val_res: Optional[ValidationResult]) -> ValidationResult:
    """The single enforcement point: every inference path calls this before touching a model."""
    if val_res is None or not isinstance(val_res, ValidationResult):
        raise InputNotValidatedError("Inference requires a ValidationResult from validate_satellite_input().")
    if not val_res.is_valid_for_segmentation or val_res.model_input is None:
        raise InputNotValidatedError(
            f"Input rejected by the validation gate ({val_res.state.value}): "
            f"{val_res.rejection_reason or val_res.status_message}")
    return val_res


def get_session(model_name: str):
    """Hash-verified ONNX Runtime session for a served model (created once per process)."""
    models = served_models()
    if model_name not in models:
        raise ValueError(f"Unknown architecture '{model_name}'. Served models: {list(models)}")
    with _lock:
        if model_name not in _sessions:
            import onnxruntime as ort
            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            opts.intra_op_num_threads = 2
            opts.inter_op_num_threads = 1
            # Measured (both models, macOS arm64): arena on + memory-pattern off = 376 MB peak vs 444 MB default,
            # same latency; disabling the arena raised memory and slowed UNet++ by ~70 %.
            opts.enable_mem_pattern = False
            path = resolve(models[model_name]["artifact"])
            _sessions[model_name] = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        return _sessions[model_name]


def segment_probabilities(val_res: ValidationResult, model_name: str) -> Tuple[np.ndarray, float]:
    """Water probability map (256x256 float32) for a validated input, and inference latency in ms."""
    val_res = ensure_validated(val_res)
    session = get_session(model_name)
    t0 = time.perf_counter()
    logits = session.run(None, {session.get_inputs()[0].name: val_res.model_input})[0]
    latency = (time.perf_counter() - t0) * 1000.0
    probs = 1.0 / (1.0 + np.exp(-logits.astype(np.float64)))
    return probs.reshape(256, 256).astype(np.float32), latency


FALLBACK_ENGINE_NAME = "PyTorch (CPU) — internal fallback, hash-verified checkpoint"


def segment_with_fallback(val_res: ValidationResult, model_name: str = "fpn") -> Tuple[np.ndarray, float, str]:
    """Production entry point: ONNX Runtime (CPU) first. Only if the ONNX artifact cannot be resolved/verified or
    ONNX Runtime is missing, fall back to the PyTorch reference engine (src.inference), which loads the SHA-256-verified
    checkpoint with strict weights. Not user-selectable. Returns (probs, latency_ms, engine_actually_used).
    Validation errors are never swallowed: an unvalidated input fails on both paths."""
    ensure_validated(val_res)
    try:
        probs, lat = segment_probabilities(val_res, model_name)
        return probs, lat, ENGINE_NAME
    except (ArtifactError, ImportError) as onnx_err:
        try:
            from src.inference import segment_probabilities as pytorch_segment, HAS_TORCH
        except Exception as e:  # noqa: BLE001 — torch-free deployment
            raise ArtifactError(f"ONNX model unavailable ({onnx_err}); PyTorch fallback not installed ({type(e).__name__}).") from onnx_err
        if not HAS_TORCH:
            raise ArtifactError(f"ONNX model unavailable ({onnx_err}); PyTorch fallback not installed.") from onnx_err
        probs, lat = pytorch_segment(val_res, model_name, engine="pytorch")
        return probs, lat, FALLBACK_ENGINE_NAME


def threshold_to_masks(probs: np.ndarray, threshold: float, original_size: Tuple[int, int]) -> Tuple[np.ndarray, np.ndarray]:
    """(mask at 256x256, mask at original resolution). Water := probability >= threshold."""
    if not (0.0 <= threshold <= 1.0):
        raise ValueError(f"Threshold must be in [0.0, 1.0], got {threshold}")
    m256 = (probs >= threshold).astype(np.uint8)
    w, h = original_size
    full = np.asarray(Image.fromarray(m256 * 255, mode="L").resize((w, h), Image.NEAREST)) > 127
    return m256, full.astype(np.uint8)


def summarize_prediction(val_res: ValidationResult, probs: np.ndarray, threshold: float,
                         allow_nominal_approximation: Optional[bool] = None) -> Dict[str, Any]:
    """Masks, coverage and area for one probability map; coverage and area use the full-resolution mask."""
    m256, full = threshold_to_masks(probs, threshold, val_res.original_size)
    area, note = calculate_water_area_km2(full, val_res, allow_nominal_approximation=allow_nominal_approximation)
    return {
        "threshold": float(threshold),
        "mask_array_256": m256,
        "binary_mask": full,
        "mask_image": Image.fromarray(full * 255, mode="L"),
        "water_pixels": int(full.sum()),
        "total_pixels": int(full.size),
        "water_coverage_pct": round(float(full.mean() * 100.0), 4),
        "water_area_km2": area,
        "area_note": note,
    }


def predict(val_res: ValidationResult, model_name: str, threshold: float = 0.5,
            allow_nominal_approximation: Optional[bool] = None) -> Dict[str, Any]:
    probs, latency = segment_probabilities(val_res, model_name)
    out = summarize_prediction(val_res, probs, threshold, allow_nominal_approximation)
    out.update(model_name=model_name, engine=ENGINE_NAME, latency_ms=round(latency, 2), probability_map_256=probs,
               validation_state=val_res.state.value)
    return out
