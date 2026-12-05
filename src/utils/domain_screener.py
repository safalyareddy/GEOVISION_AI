"""
GeoVision AI — Satellite / aerial domain screener (production, ONNX Runtime only).

A logistic-regression probe on ImageNet ResNet34 features decides whether an image looks like
top-down remote-sensing imagery. The feature extractor ships as one int8-quantised ONNX graph
(domain_screener.int8.onnx, ~21.5 MB, resolved and SHA-256-verified by src/utils/artifacts.py).
The probe was fitted on those int8 features and its thresholds were chosen on a calibration split
only (scripts/calibrate_domain_screener.py; results in reports/input_validation/).

Startup self-check: before first use, the screener scores fixed reference images and compares them
with the scores recorded at calibration. A drift above SELF_CHECK_TOLERANCE (e.g. a different CPU's
int8 kernels behaving differently) marks screening "unavailable", and the validator then falls back
to its conservative policy (explicit user confirmation, never automatic acceptance).

The screener is a statistical screen, not proof; it is never presented as geospatial verification.
"""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw

logger = logging.getLogger("geovision.domain_screener")

# Provenance of the ImageNet encoder the ONNX graph was exported from (used by the export script).
ENCODER_REPO = "smp-hub/resnet34.imagenet"
ENCODER_REVISION = "7a57b34f723329ff020b3f8bc41771163c519d0c"
ENCODER_FILENAME = "model.safetensors"
ENCODER_SHA256 = "6549ccd46a2d20a0a74fca866cfc5c6f9b3672d468b0a92aa94a58545a61103e"
PROBE_PATH = Path(__file__).resolve().parent / "assets" / "domain_probe_v1.json"
SAMPLE_IMAGE = Path(__file__).resolve().parents[2] / "assets" / "demo" / "patch_0047.png"
SELF_CHECK_TOLERANCE = 0.05

_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)
_INPUT = 224


@dataclass
class ScreeningResult:
    available: bool
    score: Optional[float]            # calibrated probability of remote-sensing domain, or None
    decision: str                     # "satellite" / "ambiguous" / "non_satellite" / "unavailable"
    detail: str
    probe_version: Optional[str] = None


def preprocess(rgb: np.ndarray) -> np.ndarray:
    """(H, W, 3) uint8 -> (3, 224, 224) float32: shorter side to 224 (bicubic), centre crop, ImageNet norm."""
    img = Image.fromarray(rgb, mode="RGB")
    s = _INPUT / min(img.size)
    img = img.resize((max(_INPUT, round(img.width * s)), max(_INPUT, round(img.height * s))), Image.BICUBIC)
    left, top = (img.width - _INPUT) // 2, (img.height - _INPUT) // 2
    a = np.asarray(img.crop((left, top, left + _INPUT, top + _INPUT)), np.float32) / 255.0
    return ((a - _MEAN) / _STD).transpose(2, 0, 1).copy()


def reference_images() -> dict:
    """Fixed inputs for the startup self-check: the bundled satellite sample and a deterministic logo."""
    logo = Image.new("RGB", (512, 512), (250, 249, 244))
    d = ImageDraw.Draw(logo)
    d.ellipse([126, 80, 386, 340], fill=(220, 40, 90))
    d.rectangle([180, 380, 330, 430], fill=(30, 30, 30))
    refs = {"synthetic_logo": np.asarray(logo, np.uint8)}
    if SAMPLE_IMAGE.exists():
        refs["bundled_sample"] = np.asarray(Image.open(SAMPLE_IMAGE).convert("RGB"), np.uint8)
    return refs


class _Probe:
    _data = None

    @classmethod
    def get(cls) -> dict:
        if cls._data is None:
            data = json.loads(PROBE_PATH.read_text())
            data["_w"] = np.asarray(data["coef"], np.float64)
            cls._data = data
        return cls._data


def _score(features: np.ndarray, probe: dict) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-(features.astype(np.float64) @ probe["_w"] + probe["intercept"])))


class _Session:
    """ONNX Runtime session for the int8 feature graph, created once and self-checked."""
    _lock = threading.Lock()
    _session = None
    _error: Optional[str] = None

    @classmethod
    def get(cls):
        with cls._lock:
            if cls._session is None and cls._error is None:
                try:
                    import onnxruntime as ort
                    from src.utils.artifacts import resolve
                    opts = ort.SessionOptions()
                    opts.intra_op_num_threads = 2
                    opts.inter_op_num_threads = 1
                    opts.enable_mem_pattern = False   # same measured setting as src/serving.py
                    sess = ort.InferenceSession(str(resolve("domain_screener")), opts, providers=["CPUExecutionProvider"])
                    cls._self_check(sess)
                    cls._session = sess
                except Exception as e:
                    cls._error = f"{type(e).__name__}: {e}"
                    logger.warning("Domain screener unavailable: %s", cls._error)
            return cls._session, cls._error

    @staticmethod
    def _self_check(sess) -> None:
        probe = _Probe.get()
        expected = probe.get("self_check", {})
        if not expected:
            raise RuntimeError("probe has no recorded self-check scores")
        refs = reference_images()
        for name, want in expected.items():
            if name not in refs:
                continue
            got = float(_score(sess.run(None, {"image": preprocess(refs[name])[None]})[0], probe)[0])
            if abs(got - want) > SELF_CHECK_TOLERANCE:
                raise RuntimeError(f"self-check failed on {name}: score {got:.4f} vs recorded {want:.4f}")

    @classmethod
    def reset(cls):  # tests
        with cls._lock:
            cls._session, cls._error = None, None


def extract_features(rgb_batch) -> np.ndarray:
    """Probe features (N, 1280) for a list of (H, W, 3) uint8 arrays. Raises if the screener is unavailable."""
    session, err = _Session.get()
    if session is None:
        raise RuntimeError(f"Screener unavailable: {err}")
    x = np.stack([preprocess(a) for a in rgb_batch]).astype(np.float32)
    return session.run(None, {"image": x})[0].astype(np.float64)


def probe_thresholds() -> dict:
    p = _Probe.get()
    return {"accept": p["threshold_accept"], "reject": p["threshold_reject"], "version": p["version"]}


def screen(rgb: np.ndarray) -> ScreeningResult:
    try:
        probe = _Probe.get()
    except Exception as e:
        return ScreeningResult(False, None, "unavailable", f"Screening probe could not be loaded: {e}")
    try:
        x = extract_features([rgb])[0]
    except Exception as e:
        return ScreeningResult(False, None, "unavailable", str(e), probe["version"])
    score = float(_score(x[None], probe)[0])
    if score >= probe["threshold_accept"]:
        decision = "satellite"
    elif score < probe["threshold_reject"]:
        decision = "non_satellite"
    else:
        decision = "ambiguous"
    return ScreeningResult(True, score, decision,
                           f"Remote-sensing domain score {score:.3f} (accept >= {probe['threshold_accept']:.3f}, "
                           f"reject < {probe['threshold_reject']:.3f}).", probe["version"])
