"""
GeoVision AI — Safe image decoding for user uploads.

Decodes PNG / JPEG / TIFF (including 16-bit, float and multi-band GeoTIFF) into a single
8-bit RGB representation using the image's *real* sample type, instead of relying on
PIL's mode conversion, which silently truncates 16-bit samples to their high byte and
clips other modes to white.

The segmentation models were trained on 8-bit RGB PNG tiles whose pixel values are low
(median ~22/255). That export is consistent with surface reflectance x 255, but the original
export recipe is not documented, so any conversion of non-8-bit data to that scale is
recorded as an *assumed* conversion and surfaced to the user.
"""

from __future__ import annotations

import io
import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image, ImageOps

# Resource limits (decompression-bomb protection). Pixel limits are checked from the
# header before the pixel data is decoded.
MAX_UPLOAD_BYTES = 32 * 1024 * 1024
MAX_PIXELS = 2048 * 2048           # measured: a 4096^2 upload peaked at ~1.2 GB RSS; the model only sees 256x256
MIN_DIMENSION = 32
MAX_DIMENSION = 8192
MIN_ASPECT_RATIO, MAX_ASPECT_RATIO = 0.2, 5.0
Image.MAX_IMAGE_PIXELS = MAX_PIXELS

# Reflectance-scale assumptions for non-8-bit rasters (see module docstring).
INTEGER_REFLECTANCE_SCALE = 10000.0      # Sentinel-2 L1C/L2A digital-number convention
MAX_PLAUSIBLE_INTEGER_P99 = 20000.0
MAX_PLAUSIBLE_FLOAT_P99 = 2.0
MAX_INVALID_FRACTION = 0.5

FORMAT_PNG, FORMAT_JPEG, FORMAT_TIFF = "PNG", "JPEG", "TIFF"


class DecodeError(ValueError):
    """Raised when a payload cannot be decoded into a supported RGB raster."""


@dataclass
class DecodedImage:
    rgb: np.ndarray                      # (H, W, 3) uint8, model-domain radiometry
    container: str                       # PNG / JPEG / TIFF
    source_dtype: str                    # dtype of the stored samples
    source_bands: int
    radiometric_conversion: str          # "none" or a description of the assumed mapping
    invalid_pixel_count: int = 0         # NaN / Inf samples replaced by 0 (no-data)
    alpha_composited: bool = False
    notes: List[str] = field(default_factory=list)

    @property
    def width(self) -> int:
        return int(self.rgb.shape[1])

    @property
    def height(self) -> int:
        return int(self.rgb.shape[0])

    def to_pil(self) -> Image.Image:
        return Image.fromarray(self.rgb, mode="RGB")


def sniff_container(raw: bytes) -> Optional[str]:
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return FORMAT_PNG
    if raw.startswith(b"\xff\xd8\xff"):
        return FORMAT_JPEG
    if raw[:4] in (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+"):
        return FORMAT_TIFF
    return None


def _check_dims(width: int, height: int) -> None:
    if width < MIN_DIMENSION or height < MIN_DIMENSION:
        raise DecodeError(
            f"Image dimensions ({width}x{height}) are below minimum supported size "
            f"({MIN_DIMENSION}x{MIN_DIMENSION})."
        )
    if width > MAX_DIMENSION or height > MAX_DIMENSION or width * height > MAX_PIXELS:
        raise DecodeError(
            f"Image dimensions ({width}x{height}) exceed the supported limit "
            f"({MAX_DIMENSION} px per side and {MAX_PIXELS:,} pixels in total)."
        )
    aspect = width / height
    if aspect < MIN_ASPECT_RATIO or aspect > MAX_ASPECT_RATIO:
        raise DecodeError(
            f"Extreme aspect ratio ({aspect:.3g}:1): the image would be heavily distorted when resized to the "
            f"square 256x256 model input (supported range {MIN_ASPECT_RATIO}-{MAX_ASPECT_RATIO})."
        )


def _to_uint8_model_domain(arr: np.ndarray) -> Tuple[np.ndarray, str, int]:
    """Map (H, W, 3) samples of any numeric dtype to uint8 in the model's radiometric domain."""
    invalid = 0
    if arr.dtype == np.uint8:
        return arr, "none", 0
    if arr.dtype == bool:
        raise DecodeError("Binary (1-bit) rasters are not supported for RGB segmentation.")

    is_int = np.issubdtype(arr.dtype, np.integer)
    if is_int:
        invalid = 0
    else:
        invalid = int(np.count_nonzero(~np.isfinite(arr)))
        if invalid / arr.size > MAX_INVALID_FRACTION:
            raise DecodeError(f"Invalid pixel values: {invalid / arr.size:.0%} of samples are NaN or infinite.")

    # Range statistics from a strided subsample (<= ~1M samples) to bound memory on large rasters.
    step = max(1, int(np.sqrt(arr.shape[0] * arr.shape[1] / 3.5e5)))
    sub = arr[::step, ::step].astype(np.float32)
    sub = sub[np.isfinite(sub)]
    p99 = float(np.percentile(sub, 99)) if sub.size else 0.0
    vmin = float(sub.min()) if sub.size else 0.0
    if is_int:
        if vmin < 0 or p99 > MAX_PLAUSIBLE_INTEGER_P99:
            raise DecodeError(
                f"Unsupported radiometric range for {arr.dtype} data (99th percentile {p99:.0f}). "
                "Expected reflectance digital numbers (0-10000 scale) or an 8-bit RGB export."
            )
        factor = 255.0 / INTEGER_REFLECTANCE_SCALE
        note = f"assumed reflectance = DN / {INTEGER_REFLECTANCE_SCALE:.0f}, mapped x255 to 8-bit"
    else:
        if p99 > MAX_PLAUSIBLE_FLOAT_P99 or vmin < -0.5:
            raise DecodeError(
                f"Unsupported radiometric range for floating-point data (99th percentile {p99:.3f}). "
                "Expected surface reflectance in [0, 1]."
            )
        factor = 255.0
        note = "assumed float reflectance in [0, 1], mapped x255 to 8-bit"

    out = np.empty(arr.shape, np.uint8)
    for r in range(0, arr.shape[0], 512):          # row blocks: float32 working set <= 512 rows
        blk = arr[r:r + 512].astype(np.float32)
        if invalid:
            blk[~np.isfinite(blk)] = 0.0            # NaN / Inf -> no-data (0), counted above
        out[r:r + 512] = np.clip(np.rint(blk * factor), 0, 255).astype(np.uint8)
    return out, note, invalid


def _decode_tiff(raw: bytes) -> DecodedImage:
    import tifffile

    try:
        with tifffile.TiffFile(io.BytesIO(raw)) as tf:
            page = tf.pages[0]
            shape = tuple(int(s) for s in page.shape)
            photometric = getattr(page.photometric, "name", str(page.photometric))
            planar = getattr(page.planarconfig, "name", str(page.planarconfig))
            if len(shape) == 2:
                h, w, bands = shape[0], shape[1], 1
            elif len(shape) == 3:
                if planar == "SEPARATE":
                    bands, h, w = shape
                else:
                    h, w, bands = shape
            else:
                raise DecodeError(f"Unsupported TIFF layout with shape {shape}.")
            _check_dims(w, h)
            arr = page.asarray()
    except DecodeError:
        raise
    except Exception as e:  # truncated / malformed TIFF
        raise DecodeError(f"Corrupted or unreadable TIFF file: {type(e).__name__}: {e}") from e

    if arr.ndim == 3 and planar == "SEPARATE":
        arr = np.moveaxis(arr, 0, -1)
    notes: List[str] = []
    if bands == 1:
        raise DecodeError(
            "Single-band raster: the segmentation models require a 3-band true-colour image "
            "(red, green, blue; Sentinel-2 B04, B03, B02)."
        )
    if photometric != "RGB":
        if bands == 3:
            notes.append(f"TIFF photometric interpretation is {photometric}; band order assumed to be R, G, B.")
        else:
            raise DecodeError(
                f"{bands}-band raster with photometric interpretation {photometric}: band order cannot be "
                "determined. Export a 3-band true-colour (R, G, B) GeoTIFF."
            )
    elif bands > 3:
        notes.append(f"{bands}-band RGB TIFF: extra band(s) ignored; first three bands used as R, G, B.")
    rgb, conversion, invalid = _to_uint8_model_domain(np.ascontiguousarray(arr[..., :3]))
    return DecodedImage(rgb=rgb, container=FORMAT_TIFF, source_dtype=str(arr.dtype), source_bands=bands,
                        radiometric_conversion=conversion, invalid_pixel_count=invalid, notes=notes)


def _png_bit_depth(raw: bytes) -> int:
    # IHDR is always the first chunk: 8-byte signature, 4 length, 4 type, then width, height, depth.
    return raw[24] if len(raw) > 25 else 8


def _decode_png16(raw: bytes) -> DecodedImage:
    import cv2

    arr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
    if arr is None:
        raise DecodeError("Corrupted or unreadable 16-bit PNG file.")
    _check_dims(arr.shape[1], arr.shape[0])
    if arr.ndim == 2:
        raise DecodeError(
            "Single-band (grayscale) 16-bit PNG: the segmentation models require a 3-band true-colour image."
        )
    bands = arr.shape[2]
    rgb_src = cv2.cvtColor(arr[..., :3], cv2.COLOR_BGR2RGB)   # OpenCV decodes as B, G, R
    rgb, conversion, invalid = _to_uint8_model_domain(rgb_src)
    notes = ["Alpha channel ignored."] if bands == 4 else []
    return DecodedImage(rgb=rgb, container=FORMAT_PNG, source_dtype=str(arr.dtype), source_bands=bands,
                        radiometric_conversion=conversion, invalid_pixel_count=invalid, notes=notes)


def _decode_pil(raw: bytes, container: str) -> DecodedImage:
    try:
        img = Image.open(io.BytesIO(raw))
        _check_dims(img.width, img.height)
        img.load()  # forces full decode: detects truncated files
    except DecodeError:
        raise
    except Image.DecompressionBombError as e:
        raise DecodeError(f"Image exceeds the decompression safety limit: {e}") from e
    except Exception as e:
        raise DecodeError(f"Corrupted or unreadable {container} file: {type(e).__name__}: {e}") from e

    notes: List[str] = []
    if container == FORMAT_JPEG:
        img = ImageOps.exif_transpose(img)
    mode = img.mode
    alpha = False
    if mode in ("I;16", "I;16B", "I", "F", "1"):
        raise DecodeError(f"Single-band image (mode {mode}): a 3-band true-colour image is required.")
    if mode in ("L", "LA"):
        raise DecodeError(
            "Grayscale image: the segmentation models require a 3-band true-colour (R, G, B) image."
        )
    if mode in ("RGBA", "LA", "PA") or (mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        base = Image.new("RGB", rgba.size, (0, 0, 0))   # transparent = no-data = 0, as in the training tiles
        base.paste(rgba, mask=rgba.split()[3])
        img, alpha = base, True
        notes.append("Transparent pixels treated as no-data (black).")
    elif mode == "CMYK":
        img = img.convert("RGB")
        notes.append("CMYK JPEG converted to RGB.")
    else:
        img = img.convert("RGB")
    return DecodedImage(rgb=np.asarray(img, dtype=np.uint8), container=container, source_dtype="uint8",
                        source_bands=3, radiometric_conversion="none", alpha_composited=alpha, notes=notes)


def decode_upload(raw: bytes) -> DecodedImage:
    """Decode an uploaded payload. Raises DecodeError with a user-facing reason on failure."""
    if raw is None or len(raw) == 0:
        raise DecodeError("Zero-byte payload: the uploaded file is empty.")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise DecodeError(
            f"Oversized upload: file size ({len(raw) / 2**20:.1f} MB) exceeds the {MAX_UPLOAD_BYTES // 2**20} MB upload limit."
        )
    container = sniff_container(raw)
    if container is None:
        raise DecodeError("Unsupported or unrecognised file content: only PNG, JPEG and TIFF images are accepted.")
    if container == FORMAT_TIFF:
        return _decode_tiff(raw)
    if container == FORMAT_PNG and _png_bit_depth(raw) == 16:
        return _decode_png16(raw)
    return _decode_pil(raw, container)


def decode_pil_image(img: Image.Image) -> DecodedImage:
    """Decode an already-open PIL image (library callers). Re-encodes losslessly to reuse decode_upload."""
    buf = io.BytesIO()
    fmt = "TIFF" if img.mode in ("I;16", "I", "F") else "PNG"
    img.save(buf, format=fmt)
    return decode_upload(buf.getvalue())


def decode_array(arr: np.ndarray) -> DecodedImage:
    """Decode an in-memory array: (H, W, 3|4) or (3|4, H, W)."""
    a = np.asarray(arr)
    if a.ndim == 3 and a.shape[0] in (3, 4) and a.shape[2] not in (3, 4):
        a = np.moveaxis(a, 0, -1)
    if a.ndim != 3 or a.shape[2] not in (3, 4):
        raise DecodeError(f"Unsupported array shape {a.shape}: expected (H, W, 3) RGB.")
    _check_dims(a.shape[1], a.shape[0])
    rgb, conversion, invalid = _to_uint8_model_domain(np.ascontiguousarray(a[..., :3]))
    return DecodedImage(rgb=rgb, container="ARRAY", source_dtype=str(a.dtype), source_bands=a.shape[2],
                        radiometric_conversion=conversion, invalid_pixel_count=invalid)


# Radiometric advisory: the per-tile median luminance of the 414 project tiles lies in
# [14.7, 32.0] on the 0-255 scale (measured over dataset/*/images). The advisory band is
# half the minimum to twice the maximum. Inputs outside it are still segmented but flagged,
# because the models never saw such brightness levels.
TRAINING_MEDIAN_LUMINANCE_RANGE = (7.0, 64.0)


def radiometric_advisory(rgb: np.ndarray) -> Optional[str]:
    step = max(1, int(np.sqrt(rgb.shape[0] * rgb.shape[1] / 2.6e5)))
    sub = rgb[::step, ::step]
    lum = sub.astype(np.float32).mean(-1)
    valid = lum[sub.max(-1) > 0]
    if valid.size == 0:
        return "Image contains no valid (non-zero) pixels."
    med = float(np.median(valid))
    lo, hi = TRAINING_MEDIAN_LUMINANCE_RANGE
    if med < lo or med > hi:
        return (
            f"Image brightness (median luminance {med:.0f}/255) is outside the range seen in the training "
            f"data (about {lo:.0f}-{hi:.0f}/255). The models were trained on dark 8-bit Sentinel-2 exports; "
            "predictions on differently-scaled imagery (e.g. contrast-stretched web map screenshots) may be unreliable."
        )
    return None
