"""
GeoVision AI — PyTorch REFERENCE inference (development, research and parity testing only).

Not used by the deployed application, which serves ONNX graphs through src/serving.py and never imports
PyTorch. This module exists to evaluate all four research architectures and to check that the served ONNX
graphs reproduce the PyTorch checkpoints.

Original header:
GeoVision AI — Unified Production PyTorch Inference Pipeline

Provides standardized, safe, multi-architecture in-process inference for:
- FPN–ResNet34 (Champion)
- UNet++–ResNet34 (Baseline/Improved)
- DeepLabV3+–ResNet34 (Improved)
- SegFormer–MiT-B0 (Lightweight Vision Transformer)

Adheres strictly to:
- RGB float32 [0.0, 1.0] preprocessing parity
- Explicit device management (CPU and Apple Silicon MPS)
- torch.inference_mode() and model.eval() guarantees
- Re-use of loaded model instances (zero redundant disk loads)
- Strict cryptographic checkpoint verification before execution
"""

import io
import time
from pathlib import Path
from typing import Dict, Any, Optional, Union, List, Tuple
from PIL import Image
import numpy as np

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

from src.models import SUPPORTED_MODELS
from src.utils.model_registry import (
    load_verified_model,
    get_model_status_summary,
    MODEL_REGISTRY,
    CHAMPION_MODEL,
    is_model_available,
    resolve_checkpoint_path,
    compute_file_sha256,
)
from src.utils.input_validator import (
    validate_satellite_input,
    calculate_water_area_km2,
    prepare_validated_image,
    ValidationResult,
    ValidationState,
    InputClassification,
    AreaEstimationMode,
)

# Global in-process model cache
_MODEL_CACHE: Dict[Tuple[str, str], Any] = {}

# Standard Spatial Resolution & Nominal Sentinel-2 Ground Sample Distance
STANDARD_INPUT_SIZE = (256, 256)
NOMINAL_GSD_METERS = 10.0
PIXEL_AREA_KM2 = (NOMINAL_GSD_METERS * NOMINAL_GSD_METERS) / 1e6  # 0.0001 km^2 per pixel


def get_optimal_device(prefer_mps: bool = False) -> str:
    """Return 'mps' if Apple Silicon GPU is available and requested, else 'cpu'."""
    if not HAS_TORCH:
        return "cpu"
    if prefer_mps and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_model(model_name: str = CHAMPION_MODEL, device: str = "cpu") -> Any:
    """
    Load and cache a verified PyTorch model instance in evaluation mode.
    Guarantees strict state-dict loading and integrity checks.
    """
    if not HAS_TORCH:
        raise RuntimeError("PyTorch is required for model inference.")

    if model_name not in SUPPORTED_MODELS:
        raise ValueError(f"Unknown architecture '{model_name}'. Choose from: {list(SUPPORTED_MODELS.keys())}")

    device = device.lower()
    cache_key = (model_name, device)

    if cache_key not in _MODEL_CACHE:
        # Load verified model via registry (checks SHA-256 and strict weights match)
        model = load_verified_model(model_name=model_name, device=device)
        model.eval()
        _MODEL_CACHE[cache_key] = model

    return _MODEL_CACHE[cache_key]


def clear_model_cache() -> None:
    """Clear in-memory cached model weights."""
    _MODEL_CACHE.clear()
    if HAS_TORCH and torch.cuda.is_available():
        torch.cuda.empty_cache()


def get_model_metadata(model_name: str) -> Dict[str, Any]:
    """Retrieve verified engineering metadata for a registered model."""
    if model_name not in MODEL_REGISTRY:
        raise ValueError(f"Model '{model_name}' not found in registry.")

    meta = MODEL_REGISTRY[model_name]
    summary = get_model_status_summary().get(model_name, {})

    # Compute parameter counts based on architecture
    param_counts = {
        "fpn": 23155393,
        "unet_plusplus": 26078609,
        "deeplabv3_plus": 22437457,
        "segformer": 3714401,
    }

    encoders = {
        "fpn": "resnet34",
        "unet_plusplus": "resnet34",
        "deeplabv3_plus": "resnet34",
        "segformer": "nvidia/mit-b0",
    }

    return {
        "model_name": model_name,
        "display_name": meta.get("display_name", model_name),
        "architecture": model_name,
        "encoder": encoders.get(model_name, "resnet34"),
        "framework": "PyTorch",
        "is_champion": meta.get("is_champion", False),
        "expected_sha256": meta.get("expected_sha256"),
        "checkpoint_path": summary.get("checkpoint_path"),
        "size_mb": meta.get("size_mb"),
        "parameter_count": param_counts.get(model_name),
        "input_spatial_dimensions": [256, 256],
        "input_channels": 3,
        "normalization": "RGB float32 scaled to [0.0, 1.0]",
        "output_activation": "Sigmoid",
        "default_threshold": 0.50,
        "available": summary.get("available", False),
        "support_note": meta.get("support_note", ""),
    }


def get_model_status(model_name: Optional[str] = None) -> Union[Dict[str, Any], Dict[str, Dict[str, Any]]]:
    """Return model status summary including cache and availability state."""
    summary = get_model_status_summary()
    for name, item in summary.items():
        item["in_cache"] = any(k[0] == name for k in _MODEL_CACHE.keys())

    if model_name:
        if model_name not in summary:
            raise ValueError(f"Model '{model_name}' not in registry.")
        return summary[model_name]
    return summary



# Shared with the production runtime (single definition of the gate enforcement and mask semantics)
from src.serving import InputNotValidatedError, ensure_validated, threshold_to_masks, summarize_prediction  # noqa: E402



def segment_probabilities(val_res: ValidationResult, model_name: str, engine: str = "pytorch",
                          device: str = "cpu") -> Tuple[np.ndarray, float]:
    """PyTorch REFERENCE engine (development / parity testing only; production serves ONNX via src/serving.py).
    Consumes the identical ValidationResult.model_input tensor and the same sigmoid as production."""
    if engine.lower() != "pytorch":
        raise ValueError("src.inference is the PyTorch reference engine; ONNX inference lives in src.serving.")
    val_res = ensure_validated(val_res)
    model = load_model(model_name=model_name, device=device)
    t0 = time.perf_counter()
    with torch.inference_mode():
        out = model(torch.from_numpy(val_res.model_input).to(device))
        logits = out.get("out", out.get("logits")) if isinstance(out, dict) else getattr(out, "logits", out)
        probs = torch.sigmoid(logits.float()).cpu().numpy()
    latency = (time.perf_counter() - t0) * 1000.0
    return np.asarray(probs, dtype=np.float32).reshape(256, 256), latency


def _validate_library_input(image, allow_nominal_approximation: bool) -> ValidationResult:
    if isinstance(image, ValidationResult):
        return image
    return validate_satellite_input(image=image, filename=str(image) if isinstance(image, (str, Path)) else None,
                                    allow_nominal_approximation=allow_nominal_approximation)


def predict(
    image: Union[Image.Image, np.ndarray, str, Path, ValidationResult],
    model_name: str = CHAMPION_MODEL,
    threshold: float = 0.50,
    device: Optional[str] = None,
    engine: str = "pytorch",
    validate: bool = True,
    allow_nominal_approximation: bool = False,
) -> Dict[str, Any]:
    """
    Segment one image. The validation gate always runs (or a ValidationResult from it is passed in).
    `validate` is kept for signature compatibility; validate=False is refused because it would bypass the gate.
    Raises InputNotValidatedError (a ValueError) when the gate rejects the input.
    """
    if not validate:
        raise InputNotValidatedError("validate=False is not supported: pass a ValidationResult instead.")
    if not (0.0 <= threshold <= 1.0):
        raise ValueError(f"Threshold must be in [0.0, 1.0], got {threshold}")
    if model_name not in SUPPORTED_MODELS:
        raise ValueError(f"Unknown architecture '{model_name}'. Choose from: {list(SUPPORTED_MODELS.keys())}")
    val_res = ensure_validated(_validate_library_input(image, allow_nominal_approximation))
    target_device = device or "cpu"
    probs, latency = segment_probabilities(val_res, model_name, engine=engine, device=target_device)
    out = summarize_prediction(val_res, probs, threshold, allow_nominal_approximation=allow_nominal_approximation)
    out.update({
        "model_name": model_name,
        "engine": engine.lower(),
        "device": target_device if engine.lower() == "pytorch" else "cpu",
        "latency_ms": round(latency, 2),
        "original_dimensions": list(val_res.original_size),
        "probability_map_256": probs,
        "validation_state": val_res.state.value,
        "domain_status": val_res.domain_status.value,
        "geospatial_status": val_res.geospatial_status.value,
        "is_geospatially_verified": val_res.is_geospatially_verified,
        "validation_result": val_res,
    })
    return out


def predict_all(
    image: Union[Image.Image, np.ndarray, str, Path, ValidationResult],
    threshold: float = 0.50,
    device: Optional[str] = None,
    engine: str = "pytorch",
    validate: bool = True,
    allow_nominal_approximation: bool = False,
) -> Dict[str, Dict[str, Any]]:
    """Run every available model on one validated input (validation happens once and is shared)."""
    if not validate:
        raise InputNotValidatedError("validate=False is not supported: pass a ValidationResult instead.")
    val_res = ensure_validated(_validate_library_input(image, allow_nominal_approximation))
    results: Dict[str, Dict[str, Any]] = {}
    for model_name in SUPPORTED_MODELS:
        if is_model_available(model_name):
            try:
                results[model_name] = predict(val_res, model_name=model_name, threshold=threshold, device=device,
                                              engine=engine, allow_nominal_approximation=allow_nominal_approximation)
            except Exception as e:
                results[model_name] = {"error": f"{type(e).__name__}: {e}", "model_name": model_name}
    return results


# -----------------------------------------------------------------------------
# Reference-engine helpers (moved here from the former PyTorch-based app.py; the production app
# is torch-free and uses src/serving.py). Each helper validates the image through the gate first.
# -----------------------------------------------------------------------------
def get_cached_pytorch_model(model_name: str) -> Any:
    return load_model(model_name=model_name, device="cpu")


def _reference_inference(image: Image.Image, threshold: float, engine: str, model_name: str):
    val = validate_satellite_input(image=image)
    probs, latency = segment_probabilities(val, model_name, engine=engine)
    pred = summarize_prediction(val, probs, threshold)
    return pred["mask_image"], pred["mask_array_256"], latency, pred["water_coverage_pct"], pred["water_area_km2"]


def run_pytorch_inference(model: Any, image: Image.Image, threshold: float, model_name: str = CHAMPION_MODEL):
    """(mask_img, mask_256, latency_ms, coverage_pct, area_km2_or_None). Area is None without verified georeferencing."""
    return _reference_inference(image, threshold, "pytorch", model_name)


