"""
GeoVision AI — Shared satellite-input validation gate.

Every user-supplied image passes through validate_satellite_input() before any model runs.
The gate makes three separate decisions and reports each one in its own field:

1. File / image validity (decode, size, bands, sample type)       -> STATE_E if it fails
2. Remote-sensing domain screening (src/utils/domain_screener.py) -> domain_status
3. Geospatial metadata verification (src/utils/geotiff.py)        -> geospatial_status

and derives the area-estimation method from (3) plus the user's explicit opt-in to the nominal
approximation. The five user-facing states:

- STATE_A_VERIFIED_GEOSPATIAL   satellite-like domain AND internally consistent GeoTIFF CRS/transform/units
- STATE_B_UNVERIFIED_GEOSPATIAL satellite-like domain (or the bundled sample), no usable georeferencing
- STATE_C_AMBIGUOUS_INPUT       domain score in the ambiguous band, screening unavailable, or conflicting
                                evidence. Segmentation only after explicit user confirmation, which is
                                recorded as confirmation, never as verification.
- STATE_D_NON_SATELLITE         screened as non-remote-sensing content (photo, logo, document, ...), or blank
- STATE_E_INVALID_IMAGE         empty, corrupt, truncated, unsupported, oversized, wrong band count, NaN-heavy

"Verified" geospatial metadata means the embedded tags are present, parseable and physically
consistent. It does not mean the coordinates were checked against the ground.
"""

from __future__ import annotations

import hashlib
import io
import logging
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image

from src.utils import domain_screener
from src.utils.geotiff import GeoReference, GeoStatus, parse_georeference
from src.utils.image_decoding import (
    MAX_UPLOAD_BYTES,
    MIN_DIMENSION,
    DecodedImage,
    DecodeError,
    decode_array,
    decode_upload,
    radiometric_advisory,
    sniff_container,
)

logger = logging.getLogger("geovision.input_validator")

MODEL_INPUT_SIZE = (256, 256)
PREVIEW_MAX_SIDE = 1024
NOMINAL_GSD_M = 10.0
SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
REJECTION_MESSAGE = (
    "This image does not appear to be supported satellite imagery. "
    "Upload a satellite/aerial remote-sensing image or use the provided Sentinel-2 sample."
)
BUNDLED_SAMPLE_DIR = Path(__file__).resolve().parents[2] / "assets" / "demo"
CONSUMER_CAMERA_MAKES = ("apple", "canon", "nikon", "sony", "samsung", "google", "xiaomi", "huawei",
                         "olympus", "fujifilm", "panasonic", "leica", "motorola", "oneplus", "oppo", "vivo")


class ValidationState(str, Enum):
    STATE_A_VERIFIED_GEOSPATIAL = "STATE_A_VERIFIED_GEOSPATIAL"
    STATE_B_UNVERIFIED_GEOSPATIAL = "STATE_B_UNVERIFIED_GEOSPATIAL"
    STATE_C_AMBIGUOUS_INPUT = "STATE_C_AMBIGUOUS_INPUT"
    STATE_D_NON_SATELLITE = "STATE_D_NON_SATELLITE"
    STATE_E_INVALID_IMAGE = "STATE_E_INVALID_IMAGE"


class InputClassification(str, Enum):
    """Legacy single-label classification kept for existing callers."""
    VERIFIED_PROJECT_SAMPLE = "VERIFIED_PROJECT_SAMPLE"
    VERIFIED_GEOSPATIAL_INPUT = "VERIFIED_GEOSPATIAL_INPUT"
    # Legacy name: means "screened as satellite-domain, georeferencing unverified".
    # Nothing is "declared by the user" any more; the value is kept for compatibility.
    USER_DECLARED_SATELLITE_UNVERIFIED = "USER_DECLARED_SATELLITE_UNVERIFIED"
    AMBIGUOUS_INPUT = "AMBIGUOUS_INPUT"
    UNSUPPORTED_INPUT = "UNSUPPORTED_INPUT"
    UNSUPPORTED_PHOTOGRAPH = "UNSUPPORTED_INPUT"  # alias
    INVALID_IMAGE = "INVALID_IMAGE"
    INFERENCE_FAILED = "INFERENCE_FAILED"


class DomainStatus(str, Enum):
    DOMAIN_CONFIRMED_SATELLITE = "DOMAIN_CONFIRMED_SATELLITE"     # screener score >= accept threshold
    DOMAIN_PROJECT_SAMPLE = "DOMAIN_PROJECT_SAMPLE"               # byte-identical bundled sample
    DOMAIN_USER_CONFIRMED = "DOMAIN_USER_CONFIRMED"               # ambiguous + explicit user confirmation
    DOMAIN_AMBIGUOUS = "DOMAIN_AMBIGUOUS"
    DOMAIN_SCREENING_UNAVAILABLE = "DOMAIN_SCREENING_UNAVAILABLE"
    DOMAIN_NON_SATELLITE = "DOMAIN_NON_SATELLITE"
    DOMAIN_INVALID_FILE = "DOMAIN_INVALID_FILE"


class GeospatialStatus(str, Enum):
    GEOSPATIAL_VERIFIED = "GEOSPATIAL_VERIFIED"                   # consistent CRS + transform + units
    GEOSPATIAL_PROJECT_SAMPLE = "GEOSPATIAL_PROJECT_SAMPLE"       # legacy; no longer emitted (sample is unverified)
    GEOSPATIAL_UNVERIFIED = "GEOSPATIAL_UNVERIFIED"               # no tags, or tags that cannot support area
    GEOSPATIAL_INVALID = "GEOSPATIAL_INVALID"                     # tags present but malformed / non-physical
    GEOSPATIAL_NOT_APPLICABLE = "GEOSPATIAL_NOT_APPLICABLE"       # input rejected before geo checks matter


class AreaEstimationMode(str, Enum):
    AREA_MODE_EXACT_GEOSPATIAL = "AREA_MODE_EXACT_GEOSPATIAL"
    AREA_MODE_NOMINAL_APPROXIMATION = "AREA_MODE_NOMINAL_APPROXIMATION"
    AREA_MODE_DISABLED = "AREA_MODE_DISABLED"


@dataclass
class ValidationResult:
    is_valid_for_segmentation: bool
    is_geospatially_verified: bool
    state: ValidationState
    legacy_classification: InputClassification
    domain_status: DomainStatus
    geospatial_status: GeospatialStatus
    area_estimation_mode: AreaEstimationMode
    semantic_score: float                       # screener score in [0, 1]; 0.0 when not screened
    rejection_reason: Optional[str] = None
    status_message: str = ""
    crs_info: Optional[str] = None
    pixel_scale_m: Optional[Tuple[float, float]] = None
    pixel_area_m2: Optional[float] = None       # only for uniform-pixel projected CRSs
    coordinates_in_degrees: bool = False
    clean_image: Optional[Image.Image] = None   # validated 8-bit RGB preview (<= 1024 px side; original_size holds the true size)
    metadata: Dict[str, Any] = field(default_factory=dict)
    # new fields
    input_sha256: Optional[str] = None
    model_input: Optional[np.ndarray] = None    # (1, 3, 256, 256) float32 in [0, 1], shared by PyTorch and ONNX
    original_size: Optional[Tuple[int, int]] = None   # (width, height)
    georeference: Optional[GeoReference] = None
    screening_detail: Optional[str] = None
    requires_user_confirmation: bool = False
    user_confirmed: bool = False
    advisories: List[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


_SAMPLE_HASHES: Optional[Dict[str, str]] = None


def bundled_sample_hashes() -> Dict[str, str]:
    """SHA-256 of the bundled demo images (assets/demo/*.png except masks)."""
    global _SAMPLE_HASHES
    if _SAMPLE_HASHES is None:
        _SAMPLE_HASHES = {}
        if BUNDLED_SAMPLE_DIR.exists():
            for p in BUNDLED_SAMPLE_DIR.glob("*.png"):
                if not p.stem.endswith("_mask"):
                    _SAMPLE_HASHES[_sha256(p.read_bytes())] = p.name
    return _SAMPLE_HASHES


def validate_raw_payload(raw_bytes: Optional[bytes] = None, filename: Optional[str] = None) -> Tuple[bool, Optional[str]]:
    """Cheap pre-decode checks: size, declared extension, and magic bytes (content decides, not the name)."""
    if raw_bytes is not None:
        if len(raw_bytes) == 0:
            return False, "Zero-byte payload: the uploaded file is empty."
        if len(raw_bytes) > MAX_UPLOAD_BYTES:
            return False, f"Oversized upload: file size ({len(raw_bytes) / 2**20:.2f} MB) exceeds the {MAX_UPLOAD_BYTES // 2**20} MB upload limit."
    if filename:
        ext = Path(filename).suffix.lower()
        if ext and ext not in SUPPORTED_EXTENSIONS:
            return False, f"Unsupported file extension '{ext}'. Only PNG, JPEG and TIFF are supported."
    if raw_bytes is not None and sniff_container(raw_bytes) is None:
        return False, "Invalid MIME / content mismatch: the byte stream is not a PNG, JPEG or TIFF image."
    return True, None


def _model_input(rgb: np.ndarray) -> np.ndarray:
    """Single preprocessing path used by both engines: bilinear resize to 256x256, /255, NCHW float32."""
    resized = Image.fromarray(rgb, mode="RGB").resize(MODEL_INPUT_SIZE, resample=Image.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    return np.ascontiguousarray(arr.transpose(2, 0, 1)[None])


def _camera_make(raw: bytes) -> Optional[str]:
    try:
        exif = Image.open(io.BytesIO(raw)).getexif()
        make = exif.get(0x010F)
        return str(make).strip() if make else None
    except Exception:
        return None


def _result(state: ValidationState, legacy: InputClassification, domain: DomainStatus, geo: GeospatialStatus,
            *, valid: bool, message: str, reason: Optional[str] = None, score: float = 0.0, **kw) -> ValidationResult:
    return ValidationResult(
        is_valid_for_segmentation=valid,
        is_geospatially_verified=(geo == GeospatialStatus.GEOSPATIAL_VERIFIED),
        state=state, legacy_classification=legacy, domain_status=domain, geospatial_status=geo,
        area_estimation_mode=kw.pop("area_mode", AreaEstimationMode.AREA_MODE_DISABLED),
        semantic_score=score, rejection_reason=reason, status_message=message, **kw)


def _invalid(reason: str, meta: Dict[str, Any], sha: Optional[str]) -> ValidationResult:
    return _result(ValidationState.STATE_E_INVALID_IMAGE, InputClassification.INVALID_IMAGE,
                   DomainStatus.DOMAIN_INVALID_FILE, GeospatialStatus.GEOSPATIAL_NOT_APPLICABLE,
                   valid=False, message=f"Invalid image: {reason}", reason=reason, metadata=meta, input_sha256=sha)


def _to_bytes(image: Any) -> Tuple[Optional[bytes], Optional[DecodedImage]]:
    """Normalise library inputs (path, PIL image, array) to raw bytes or an already-decoded array."""
    if isinstance(image, (str, Path)):
        return Path(image).read_bytes(), None
    if isinstance(image, np.ndarray):
        return None, decode_array(image)
    if isinstance(image, Image.Image):
        buf = io.BytesIO()
        if image.mode in ("I;16", "I;16B", "I", "F"):
            image.save(buf, format="TIFF")
        else:
            image.save(buf, format="PNG")
        return buf.getvalue(), None
    raise TypeError(f"Unsupported image input type: {type(image)}")


# ---------------------------------------------------------------------------
# the gate
# ---------------------------------------------------------------------------
def validate_satellite_input(
    image: Optional[Union[Image.Image, np.ndarray, str, Path]] = None,
    raw_bytes: Optional[bytes] = None,
    filename: Optional[str] = None,
    enable_semantic_screener: bool = True,
    allow_nominal_approximation: bool = False,
    operator_confirmed_exploratory: bool = False,
) -> ValidationResult:
    """
    Authoritative validation gate. Prefer passing raw_bytes (the uploaded file as-is): GeoTIFF tags
    and the true sample type are only available from the original bytes. A PIL image or array is
    accepted for library use; a PIL image is re-encoded losslessly, so any GeoTIFF tags it carried
    are not used.

    enable_semantic_screener=False is for tests of the file/geo layers only: it marks the domain as
    unscreened (STATE_C), it never accepts the image automatically.
    """
    meta: Dict[str, Any] = {"filename": filename or "unknown"}
    decoded: Optional[DecodedImage] = None
    try:
        if raw_bytes is None and image is not None:
            raw_bytes, decoded = _to_bytes(image)
    except DecodeError as e:
        return _invalid(str(e), meta, None)
    except Exception as e:
        return _invalid(f"Could not read the image: {type(e).__name__}: {e}", meta, None)
    if raw_bytes is None and decoded is None:
        return _invalid("No image payload provided.", meta, None)

    sha = _sha256(raw_bytes) if raw_bytes is not None else _sha256(decoded.rgb.tobytes())
    meta["sha256"] = sha

    # 1. file validity ------------------------------------------------------
    if raw_bytes is not None:
        ok, err = validate_raw_payload(raw_bytes, filename)
        if not ok:
            return _invalid(err, meta, sha)
        try:
            decoded = decode_upload(raw_bytes)
        except DecodeError as e:
            return _invalid(str(e), meta, sha)
        except Exception as e:  # defensive: unexpected decoder failure is reported, not hidden
            logger.exception("Unexpected decode failure")
            return _invalid(f"Unexpected decoder error: {type(e).__name__}: {e}", meta, sha)

    rgb = decoded.rgb
    h, w = rgb.shape[:2]
    meta.update(format=decoded.container, width=w, height=h, source_dtype=decoded.source_dtype,
                source_bands=decoded.source_bands, radiometric_conversion=decoded.radiometric_conversion,
                invalid_pixels_replaced=decoded.invalid_pixel_count, decode_notes=list(decoded.notes))
    # Preview copy only (<= 1024 px side): the full-resolution pixels are needed only to build the model and
    # screener inputs below; keeping them would cost ~50-120 MB per large upload (measured).
    clean = Image.fromarray(rgb, mode="RGB")
    if max(w, h) > PREVIEW_MAX_SIDE:
        sc = PREVIEW_MAX_SIDE / max(w, h)
        clean = clean.resize((max(1, round(w * sc)), max(1, round(h * sc))), Image.BILINEAR)
    common = dict(clean_image=clean, metadata=meta, input_sha256=sha, original_size=(w, h))

    small = np.asarray(clean.resize((min(w, 128), min(h, 128))), np.float32)
    if float(small.std(axis=(0, 1)).mean()) < 0.5 and (small.mean() < 2.0 or small.mean() > 253.0):
        kind = "black / no-data" if small.mean() < 128 else "white"
        reason = f"Blank or uniform image detected ({kind}): there is no image content to segment."
        return _result(ValidationState.STATE_D_NON_SATELLITE, InputClassification.UNSUPPORTED_INPUT,
                       DomainStatus.DOMAIN_NON_SATELLITE, GeospatialStatus.GEOSPATIAL_NOT_APPLICABLE,
                       valid=False, message=REJECTION_MESSAGE, reason=reason, **common)

    advisories: List[str] = []
    if decoded.radiometric_conversion != "none":
        advisories.append(f"Radiometric conversion applied ({decoded.radiometric_conversion}). "
                          "The models were trained on 8-bit exports whose exact scaling is undocumented.")
    adv = radiometric_advisory(rgb)
    if adv:
        advisories.append(adv)
    advisories.extend(decoded.notes)

    # 2. georeferencing (independent of the domain decision) -----------------
    georef = parse_georeference(raw_bytes) if raw_bytes is not None else GeoReference(GeoStatus.ABSENT, "In-memory array: no georeferencing.")
    geo_status = {GeoStatus.VERIFIED: GeospatialStatus.GEOSPATIAL_VERIFIED,
                  GeoStatus.INVALID: GeospatialStatus.GEOSPATIAL_INVALID}.get(georef.status, GeospatialStatus.GEOSPATIAL_UNVERIFIED)
    meta.update(georeference_status=georef.status.value, georeference_reason=georef.reason,
                crs_info=georef.crs_description, linear_unit=georef.linear_unit)
    geo_kw: Dict[str, Any] = dict(georeference=georef)
    if georef.is_verified:
        uniform = georef.model_type == "projected" and georef.epsg != 3857
        geo_kw.update(crs_info=georef.crs_description,
                      pixel_scale_m=tuple(round(v, 4) for v in georef.nominal_pixel_size_m),
                      pixel_area_m2=float(georef.pixel_area_m2_by_row(1, w)[0]) if uniform else None,
                      coordinates_in_degrees=(georef.model_type == "geographic"))
    elif georef.status != GeoStatus.ABSENT:
        advisories.append(f"Georeferencing tags found but not usable for area: {georef.reason}")

    def area_mode(geo_verified: bool) -> AreaEstimationMode:
        if geo_verified:
            return AreaEstimationMode.AREA_MODE_EXACT_GEOSPATIAL
        return AreaEstimationMode.AREA_MODE_NOMINAL_APPROXIMATION if allow_nominal_approximation else AreaEstimationMode.AREA_MODE_DISABLED

    model_in = _model_input(rgb)
    common.update(model_input=model_in, advisories=advisories, **geo_kw)

    # 3. domain ----------------------------------------------------------------
    sample_name = bundled_sample_hashes().get(sha) if raw_bytes is not None else None
    if sample_name:
        meta.update(is_project_sample=True, project_sample_name=sample_name)
        return _result(ValidationState.STATE_B_UNVERIFIED_GEOSPATIAL, InputClassification.VERIFIED_PROJECT_SAMPLE,
                       DomainStatus.DOMAIN_PROJECT_SAMPLE, geo_status, valid=True, score=1.0,
                       area_mode=area_mode(False),
                       message=(f"Bundled project sample ({sample_name}): Sentinel-2 RGB tile from the project dataset. "
                                "It carries no georeferencing and its source scene is undocumented, so area is not measured."),
                       screening_detail="Byte-identical to the bundled sample; screening not required.", **common)
    meta["is_project_sample"] = False

    if enable_semantic_screener:
        scr = domain_screener.screen(rgb)
    else:
        scr = domain_screener.ScreeningResult(False, None, "unavailable", "Screening disabled by caller.")
    score = float(scr.score) if scr.score is not None else 0.0
    meta.update(semantic_score=round(score, 4), screening_decision=scr.decision, screening_detail=scr.detail,
                probe_version=scr.probe_version)
    common["screening_detail"] = scr.detail
    make = _camera_make(raw_bytes) if raw_bytes is not None else None   # EXIF: supporting evidence only
    meta["camera_make"] = make

    if scr.decision == "non_satellite":
        return _result(ValidationState.STATE_D_NON_SATELLITE, InputClassification.UNSUPPORTED_INPUT,
                       DomainStatus.DOMAIN_NON_SATELLITE, geo_status, valid=False, score=score, message=REJECTION_MESSAGE,
                       reason=f"Screened as non-remote-sensing content. {scr.detail}"
                              + (f" EXIF camera make: {make}." if make else ""), **common)

    ambiguity: List[str] = []
    if scr.decision == "ambiguous":
        ambiguity.append(f"The domain score is in the ambiguous band. {scr.detail}")
    elif scr.decision == "unavailable":
        ambiguity.append(f"Automatic domain screening is unavailable ({scr.detail}).")
    if make:
        if any(b in make.lower() for b in CONSUMER_CAMERA_MAKES):
            ambiguity.append(f"EXIF names a consumer camera ({make}), which suggests a photograph of a screen or print.")

    if ambiguity:
        missing = " ".join(ambiguity) + (" Embedded georeferencing is present." if georef.is_verified else
                                         " No usable georeferencing is embedded.")
        if not operator_confirmed_exploratory:
            return _result(ValidationState.STATE_C_AMBIGUOUS_INPUT, InputClassification.AMBIGUOUS_INPUT,
                           DomainStatus.DOMAIN_SCREENING_UNAVAILABLE if scr.decision == "unavailable" else DomainStatus.DOMAIN_AMBIGUOUS,
                           geo_status, valid=False, score=score, requires_user_confirmation=True,
                           message="Ambiguous input: this image could not be confirmed as satellite/aerial imagery. " + missing,
                           reason=missing, **common)
        return _result(ValidationState.STATE_C_AMBIGUOUS_INPUT, InputClassification.AMBIGUOUS_INPUT,
                       DomainStatus.DOMAIN_USER_CONFIRMED, geo_status, valid=True, score=score,
                       requires_user_confirmation=True, user_confirmed=True,
                       area_mode=area_mode(georef.is_verified),
                       message=("Processed on user confirmation (exploratory). The image was NOT independently confirmed "
                                "as satellite imagery. " + missing), reason=missing, **common)

    if georef.is_verified:
        return _result(ValidationState.STATE_A_VERIFIED_GEOSPATIAL, InputClassification.VERIFIED_GEOSPATIAL_INPUT,
                       DomainStatus.DOMAIN_CONFIRMED_SATELLITE, geo_status, valid=True, score=score,
                       area_mode=AreaEstimationMode.AREA_MODE_EXACT_GEOSPATIAL,
                       message=(f"Satellite-domain image with embedded georeferencing: {georef.crs_description}, "
                                f"pixel {georef.nominal_pixel_size_m[0]:.3g} x {georef.nominal_pixel_size_m[1]:.3g} m."),
                       **common)
    return _result(ValidationState.STATE_B_UNVERIFIED_GEOSPATIAL, InputClassification.USER_DECLARED_SATELLITE_UNVERIFIED,
                   DomainStatus.DOMAIN_CONFIRMED_SATELLITE, geo_status, valid=True, score=score,
                   area_mode=area_mode(False),
                   message=("Satellite-domain image without usable georeferencing. Segmentation can run; "
                            "area is unavailable unless you enable the nominal 10 m approximation."),
                   **common)


def classify_input_image(image=None, raw_bytes=None, filename=None) -> Tuple[InputClassification, Dict[str, Any]]:
    """Legacy wrapper: (classification, metadata). Nominal area is NOT enabled implicitly."""
    res = validate_satellite_input(image=image, raw_bytes=raw_bytes, filename=filename)
    meta = dict(res.metadata)
    meta["rejection_reason"] = res.rejection_reason
    meta["validation_state"] = res.state.value
    return res.legacy_classification, meta


# ---------------------------------------------------------------------------
# area
# ---------------------------------------------------------------------------
def calculate_water_area_km2(
    water_mask_or_pixels: Union[np.ndarray, int],
    classification_or_result: Union[ValidationResult, InputClassification],
    metadata: Optional[Dict[str, Any]] = None,
    allow_nominal_approximation: Optional[bool] = None,
) -> Tuple[Optional[float], str]:
    """
    Water area with an explicit method label.

    water_mask_or_pixels: a boolean/0-1 mask at the ORIGINAL image resolution (preferred), or a
    pixel count at the original resolution. Masks at the 256x256 model resolution are rejected
    when the original image has another size, because counting them would mis-scale the area.
    """
    if not isinstance(classification_or_result, ValidationResult):
        return None, ("Area unavailable: legacy classification without a ValidationResult carries no verified "
                      "pixel geometry.")
    res = classification_or_result
    if not res.is_valid_for_segmentation:
        return None, "Area unavailable: the input was rejected by the validation gate."

    mask = None
    if isinstance(water_mask_or_pixels, np.ndarray):
        mask = water_mask_or_pixels.astype(bool)
        if res.original_size and mask.shape != (res.original_size[1], res.original_size[0]):
            raise ValueError(f"Mask shape {mask.shape} does not match the original image size "
                             f"{res.original_size[1]}x{res.original_size[0]}; upsample the mask first.")
        n = int(mask.sum())
    else:
        n = int(water_mask_or_pixels)

    if res.georeference is not None and res.georeference.is_verified:
        g = res.georeference
        if mask is not None:
            km2 = g.area_km2(mask)
            how = "per-pixel ground area from the embedded transform"
        else:
            per_row = g.pixel_area_m2_by_row(res.original_size[1], res.original_size[0])
            km2 = n * float(per_row.mean()) / 1e6
            how = "mean pixel ground area (no mask supplied)"
        approx = ""
        if g.model_type == "geographic":
            approx = " Geographic CRS: spherical-Earth cell areas (authalic radius), error typically < 0.5 %."
        elif g.epsg == 3857:
            approx = " Web Mercator: nominal metres corrected by cos²(latitude) per row."
        return round(km2, 6), (f"Geospatial calculation from embedded GeoTIFF georeferencing ({g.crs_description}), "
                               f"{how}.{approx} Accuracy depends on the correctness of the embedded tags.")

    allow = (res.area_estimation_mode == AreaEstimationMode.AREA_MODE_NOMINAL_APPROXIMATION
             if allow_nominal_approximation is None else allow_nominal_approximation)
    if allow:
        km2 = n * NOMINAL_GSD_M ** 2 / 1e6
        return round(km2, 6), ("NOMINAL APPROXIMATION, NOT A MEASUREMENT: assumes 10 m x 10 m pixels (Sentinel-2 nominal "
                               "GSD). The image has no usable georeferencing, so the real pixel size is unknown. Not "
                               "suitable for survey, legal or reporting use.")
    return None, ("Area unavailable: the image has no usable georeferencing, so pixel size is unknown. "
                  "Enable the nominal 10 m approximation to see an explicitly labelled estimate.")


# ---------------------------------------------------------------------------
# compatibility helpers
# ---------------------------------------------------------------------------
def prepare_validated_image(image: Union[Image.Image, np.ndarray, str, Path],
                            target_size: Tuple[int, int] = MODEL_INPUT_SIZE) -> Tuple[Image.Image, np.ndarray, int, int]:
    """Decode with the gate's decoder and return (clean RGB PIL, (1,3,H,W) float32, width, height).
    This does NOT run domain screening; callers that accept user input must use validate_satellite_input."""
    raw, decoded = _to_bytes(image)
    if decoded is None:
        decoded = decode_upload(raw)
    if target_size != MODEL_INPUT_SIZE:
        resized = Image.fromarray(decoded.rgb).resize(target_size, Image.BILINEAR)
        arr = (np.asarray(resized, np.float32) / 255.0).transpose(2, 0, 1)[None]
    else:
        arr = _model_input(decoded.rgb)
    return decoded.to_pil(), np.ascontiguousarray(arr), decoded.width, decoded.height


class SatelliteDomainScreener:
    """Compatibility shim over src/utils/domain_screener (the old CLIP screener was replaced)."""
    _instance = None

    @classmethod
    def get_instance(cls) -> "SatelliteDomainScreener":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def screen_image(self, image: Image.Image) -> Tuple[float, str, bool, bool]:
        r = domain_screener.screen(np.asarray(image.convert("RGB"), dtype=np.uint8))
        return (r.score or 0.0), r.decision, r.decision == "satellite", r.decision in ("ambiguous", "unavailable")


__all__ = [
    "ValidationState", "InputClassification", "DomainStatus", "GeospatialStatus", "AreaEstimationMode",
    "ValidationResult", "validate_satellite_input", "classify_input_image", "calculate_water_area_km2",
    "prepare_validated_image", "validate_raw_payload", "SatelliteDomainScreener", "MAX_UPLOAD_BYTES",
    "MIN_DIMENSION", "REJECTION_MESSAGE", "bundled_sample_hashes",
]
