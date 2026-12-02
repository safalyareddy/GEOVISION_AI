"""
GeoVision AI — Comprehensive Input Validation Unit Tests
Validates scientific safety protocols, 6-state classification, payload security,
rejection criteria, and 2-mode geospatial area quantification.
"""

import io
import math
from pathlib import Path
import numpy as np
import pytest
from PIL import Image

from src.utils.input_validator import (
    validate_satellite_input,
    classify_input_image,
    calculate_water_area_km2,
    validate_raw_payload,
    InputClassification,
    MAX_UPLOAD_BYTES,
)


def test_verified_project_sample():
    """The bundled sample is recognised by SHA-256, but it is NOT georeferenced: no area by default."""
    sample_path = Path("dataset/test/images/patch_0047.png")
    if not sample_path.exists():
        sample_path = Path("assets/demo/patch_0047.png")
    if not sample_path.exists():
        pytest.skip("patch_0047.png not found in dataset/test or assets/demo")

    raw_bytes = sample_path.read_bytes()
    img = Image.open(io.BytesIO(raw_bytes))

    classification, meta = classify_input_image(img, raw_bytes=raw_bytes, filename="arbitrary_name.png")
    assert classification == InputClassification.VERIFIED_PROJECT_SAMPLE   # legacy label: identity verified by hash
    assert meta.get("project_sample_name") == "patch_0047.png"

    res = validate_satellite_input(raw_bytes=raw_bytes, filename="arbitrary_name.png")
    assert res.is_valid_for_segmentation and not res.is_geospatially_verified
    assert res.crs_info is None                       # no invented CRS
    area_km2, note = calculate_water_area_km2(1000, res)
    assert area_km2 is None and "unavailable" in note.lower()
    area_km2, note = calculate_water_area_km2(1000, res, allow_nominal_approximation=True)
    assert area_km2 == 0.1 and "NOMINAL APPROXIMATION" in note


def test_project_sample_filename_alone_not_trusted():
    """Verify that an arbitrary image named 'patch_0047.png' without the correct hash is NOT verified as a sample."""
    # Synthetic random non-matching image
    arr = np.random.randint(40, 100, (64, 64, 3), dtype=np.uint8)
    img = Image.fromarray(arr)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    raw_bytes = buf.getvalue()

    classification, meta = classify_input_image(img, raw_bytes=raw_bytes, filename="patch_0047.png")
    assert classification != InputClassification.VERIFIED_PROJECT_SAMPLE
    # With CLIP screening, a random 64x64 image may be classified as
    # UNSUPPORTED_INPUT (non-satellite) or USER_DECLARED_SATELLITE_UNVERIFIED
    # (if it happens to look vaguely satellite-like). Either is acceptable
    # as long as it is NOT VERIFIED_PROJECT_SAMPLE.
    assert classification in (
        InputClassification.UNSUPPORTED_INPUT,
        InputClassification.USER_DECLARED_SATELLITE_UNVERIFIED,
        InputClassification.AMBIGUOUS_INPUT,
    )


def test_unsupported_photograph_exif():
    """Consumer-camera EXIF is supporting evidence only: a photo is rejected by screening; a satellite tile
    carrying phone EXIF (e.g. a photo of a screen) becomes ambiguous rather than auto-accepted."""
    from sklearn.datasets import load_sample_image

    def with_apple_exif(img):
        exif = Image.Exif()
        exif[271] = "Apple"
        exif[272] = "iPhone 15 Pro"
        buf = io.BytesIO()
        img.save(buf, format="JPEG", exif=exif.tobytes(), quality=92)
        return buf.getvalue()

    raw = with_apple_exif(Image.fromarray(load_sample_image("flower.jpg")))
    classification, meta = classify_input_image(raw_bytes=raw, filename="iphone_photo.jpg")
    assert classification == InputClassification.UNSUPPORTED_INPUT
    assert meta["camera_make"] == "Apple" or meta["validation_state"] == "STATE_D_NON_SATELLITE"

    tile = Image.open(Path("dataset/test/images/patch_0000.png")).convert("RGB")
    res = validate_satellite_input(raw_bytes=with_apple_exif(tile), filename="phone_photo_of_map.jpg")
    assert res.state.value == "STATE_C_AMBIGUOUS_INPUT"
    assert "consumer camera" in res.rejection_reason
    area_km2, note = calculate_water_area_km2(1000, res)
    assert area_km2 is None


def test_blank_white_and_blank_black_image():
    """Verify that solid uniform images (blank black, blank white) are rejected as UNSUPPORTED_INPUT."""
    # Blank Black
    black_img = Image.new("RGB", (64, 64), color=(0, 0, 0))
    cls_black, meta_black = classify_input_image(black_img, filename="blank_black.png")
    assert cls_black == InputClassification.UNSUPPORTED_INPUT
    assert "Blank or uniform image detected" in meta_black["rejection_reason"]

    # Blank White
    white_img = Image.new("RGB", (64, 64), color=(255, 255, 255))
    cls_white, meta_white = classify_input_image(white_img, filename="blank_white.png")
    assert cls_white == InputClassification.UNSUPPORTED_INPUT
    assert "Blank or uniform image detected" in meta_white["rejection_reason"]


def test_corrupted_image_and_zero_byte():
    """Verify that 0-byte payloads and corrupted file bytes are rejected as INVALID_IMAGE."""
    # Zero-byte payload
    cls_zero, meta_zero = classify_input_image(raw_bytes=b"", filename="empty.png")
    assert cls_zero == InputClassification.INVALID_IMAGE
    assert "Zero-byte" in meta_zero["rejection_reason"]

    # Corrupted bytes disguised as PNG
    corrupt_bytes = b"\x89PNG\r\n\x1a\n" + b"garbage_non_png_binary_data"
    cls_corrupt, meta_corrupt = classify_input_image(raw_bytes=corrupt_bytes, filename="corrupt.png")
    assert cls_corrupt == InputClassification.INVALID_IMAGE
    assert "Corrupted or unreadable" in meta_corrupt["rejection_reason"]


def test_oversized_upload_and_invalid_extension():
    """Verify that oversized uploads (>10MB) and unsupported extensions are rejected."""
    # Oversized payload
    large_payload = b"\x89PNG\r\n\x1a\n" + b"0" * (MAX_UPLOAD_BYTES + 1024)
    cls_large, meta_large = classify_input_image(raw_bytes=large_payload, filename="large.png")
    assert cls_large == InputClassification.INVALID_IMAGE
    assert "Oversized upload" in meta_large["rejection_reason"]

    # Unsupported extension
    dummy_img = Image.new("RGB", (64, 64), color=(60, 70, 65))
    cls_ext, meta_ext = classify_input_image(dummy_img, filename="malicious.exe")
    assert cls_ext == InputClassification.INVALID_IMAGE
    assert "Unsupported file extension" in meta_ext["rejection_reason"]


def test_mime_content_mismatch():
    """Verify that text or executables disguised as image files are rejected."""
    text_disguised = b"This is a plain text file, not a satellite image."
    cls_mime, meta_mime = classify_input_image(raw_bytes=text_disguised, filename="fake_image.png")
    assert cls_mime == InputClassification.INVALID_IMAGE
    assert "Invalid MIME" in meta_mime["rejection_reason"]


def test_invalid_dimensions_and_aspect_ratio():
    """Verify that images that are too small (<32), too large (>8192), or have extreme aspect ratios are rejected."""
    # Below minimum dimensions (16x16)
    img_tiny = Image.new("RGB", (16, 16), color=(60, 75, 70))
    cls_tiny, meta_tiny = classify_input_image(img_tiny)
    assert cls_tiny == InputClassification.INVALID_IMAGE
    assert "below minimum" in meta_tiny["rejection_reason"]

    # Extremely wide aspect ratio (600x50 = 12:1)
    img_wide = Image.new("RGB", (600, 50), color=(60, 75, 70))
    cls_wide, meta_wide = classify_input_image(img_wide)
    assert cls_wide == InputClassification.INVALID_IMAGE
    assert "Extreme aspect ratio" in meta_wide["rejection_reason"]

    # Extremely tall aspect ratio (50x600 = 0.083:1)
    img_tall = Image.new("RGB", (50, 600), color=(60, 75, 70))
    cls_tall, meta_tall = classify_input_image(img_tall)
    assert cls_tall == InputClassification.INVALID_IMAGE
    assert "Extreme aspect ratio" in meta_tall["rejection_reason"]


def _geotiff_bytes(geokeys, pixel_scale=None, tiepoint=None, transform=None, size=(256, 256)):
    """A real GeoTIFF (tifffile) carrying genuine tile pixels and the given georeferencing tags."""
    import tifffile
    rgb = np.array(Image.open(Path("dataset/test/images/patch_0000.png")).convert("RGB").resize(size))
    tags = [(34735, "H", len(geokeys), tuple(geokeys), True)]
    if pixel_scale is not None:
        tags.append((33550, "d", 3, tuple(pixel_scale), True))
    if tiepoint is not None:
        tags.append((33922, "d", 6, tuple(tiepoint), True))
    if transform is not None:
        tags.append((34264, "d", 16, tuple(transform), True))
    buf = io.BytesIO()
    tifffile.imwrite(buf, rgb, photometric="rgb", extratags=tags)
    return buf.getvalue()


# GeoKeyDirectory: header (1,1,0,N) then (key, location, count, value)
UTM33N = (1, 1, 0, 3, 1024, 0, 1, 1, 1025, 0, 1, 1, 3072, 0, 1, 32633)
WGS84_GEOGRAPHIC = (1, 1, 0, 3, 1024, 0, 1, 2, 1025, 0, 1, 1, 2048, 0, 1, 4326)
PROJECTED_NO_CODE_NO_UNITS = (1, 1, 0, 1, 1024, 0, 1, 1)
PROJECTED_USER_DEFINED_FEET = (1, 1, 0, 3, 1024, 0, 1, 1, 3072, 0, 1, 32767, 3076, 0, 1, 9002)


def test_verified_geospatial_input_with_projected_crs():
    """Real GeoTIFF, UTM 33N, 10 m pixels -> STATE A and area from the transform."""
    raw = _geotiff_bytes(UTM33N, pixel_scale=(10.0, 10.0, 0.0), tiepoint=(0, 0, 0, 500000.0, 4600000.0, 0))
    res = validate_satellite_input(raw_bytes=raw, filename="sentinel2_geotiff.tif")
    assert res.state.value == "STATE_A_VERIFIED_GEOSPATIAL"
    assert res.legacy_classification == InputClassification.VERIFIED_GEOSPATIAL_INPUT
    assert "EPSG:32633" in res.crs_info
    assert res.pixel_scale_m == (10.0, 10.0) and res.pixel_area_m2 == 100.0
    area_km2, note = calculate_water_area_km2(5000, res)
    assert area_km2 == 0.5 and "embedded GeoTIFF" in note
    mask = np.zeros((256, 256), bool); mask[:50, :100] = True
    assert calculate_water_area_km2(mask, res)[0] == 0.5


def test_geotiff_missing_crs_falls_back_to_unverified():
    """Pixel scale/tiepoint without a GeoKeyDirectory cannot support area: STATE B, area off by default."""
    import tifffile
    rgb = np.array(Image.open(Path("dataset/test/images/patch_0000.png")).convert("RGB"))
    buf = io.BytesIO()
    tifffile.imwrite(buf, rgb, photometric="rgb", extratags=[(33550, "d", 3, (10.0, 10.0, 0.0), True),
                                                             (33922, "d", 6, (0, 0, 0, 0.0, 0.0, 0), True)])
    res = validate_satellite_input(raw_bytes=buf.getvalue(), filename="missing_crs.tif")
    assert res.state.value == "STATE_B_UNVERIFIED_GEOSPATIAL"
    assert not res.is_geospatially_verified
    assert calculate_water_area_km2(2000, res)[0] is None
    area, note = calculate_water_area_km2(2000, res, allow_nominal_approximation=True)
    assert area == 0.2 and "NOMINAL APPROXIMATION" in note


def test_projected_crs_without_units_is_not_assumed_metres():
    """A projected CRS with no EPSG code and no units key must not be treated as metres."""
    raw = _geotiff_bytes(PROJECTED_NO_CODE_NO_UNITS, pixel_scale=(10.0, 10.0, 0.0), tiepoint=(0, 0, 0, 0.0, 0.0, 0))
    res = validate_satellite_input(raw_bytes=raw, filename="unknown_units.tif")
    assert res.state.value == "STATE_B_UNVERIFIED_GEOSPATIAL"
    assert res.georeference.status.value == "UNVERIFIABLE"
    assert calculate_water_area_km2(100, res)[0] is None


def test_projected_crs_in_feet_converted_to_metres():
    """ProjLinearUnitsGeoKey = foot: 30 ft pixels = 9.144 m -> 83.61 m^2 per pixel."""
    raw = _geotiff_bytes(PROJECTED_USER_DEFINED_FEET, pixel_scale=(30.0, 30.0, 0.0), tiepoint=(0, 0, 0, 0.0, 0.0, 0))
    res = validate_satellite_input(raw_bytes=raw, filename="feet.tif")
    assert res.state.value == "STATE_A_VERIFIED_GEOSPATIAL"
    assert math.isclose(res.pixel_area_m2, (30 * 0.3048) ** 2, rel_tol=1e-9)


def test_geotiff_geographic_degrees_converted_to_metres():
    """EPSG:4326 degrees: cell areas on a sphere, not degrees treated as metres."""
    raw = _geotiff_bytes(WGS84_GEOGRAPHIC, pixel_scale=(0.0001, 0.0001, 0.0), tiepoint=(0, 0, 0, 10.0, 45.0, 0))
    res = validate_satellite_input(raw_bytes=raw, filename="wgs84_degrees.tif")
    assert res.state.value == "STATE_A_VERIFIED_GEOSPATIAL"
    assert res.coordinates_in_degrees is True
    sx, sy = res.pixel_scale_m
    assert 7.5 < sx < 8.2 and 11.0 < sy < 11.2          # ~7.86 m x 11.12 m near 45 deg N
    full = np.ones((256, 256), bool)
    area, note = calculate_water_area_km2(full, res)
    R = 6371007.2
    expected = R**2 * math.radians(256 * 0.0001) * abs(math.sin(math.radians(45.0)) - math.sin(math.radians(45.0 - 256 * 0.0001))) / 1e6
    assert math.isclose(area, expected, rel_tol=1e-4)
    assert "spherical" in note


def test_geotiff_affine_transformation_rotated_pixels():
    """Rotated pixels via ModelTransformationTag in a metric CRS: area from the Jacobian determinant (100 m^2)."""
    c45, s45 = 10.0 * math.cos(math.radians(45)), 10.0 * math.sin(math.radians(45))
    transform = [c45, -s45, 0.0, 500000.0, s45, c45, 0.0, 4000000.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    raw = _geotiff_bytes(UTM33N, transform=transform)
    res = validate_satellite_input(raw_bytes=raw, filename="rotated_sentinel2.tif")
    assert res.state.value == "STATE_A_VERIFIED_GEOSPATIAL"
    assert round(res.pixel_area_m2, 6) == 100.0
    area_km2, _ = calculate_water_area_km2(1000, res)
    assert area_km2 == 0.1


def test_genuine_satellite_with_unusual_colors_or_no_exif():
    """
    Verify that genuine satellite imagery without EXIF or with unusual colors (e.g. false color NIR)
    is NOT incorrectly rejected, but accepted (via CLIP domain screener or as unverified) with disclaimer.
    """
    # Use a real satellite tile that has unusual colors (dark/low-contrast)
    # to ensure CLIP doesn't reject legitimate satellite data
    tile_path = Path("dataset/test/images/patch_0004.png")
    if not tile_path.exists():
        # Fallback: create false-color NIR-like image that CLIP should recognize as satellite
        arr = np.zeros((100, 100, 3), dtype=np.uint8)
        arr[:50, :, 0] = 220  # False-color NIR vegetation
        arr[50:, :, 2] = 200  # Deep water body
        img = Image.fromarray(arr)
    else:
        img = Image.open(tile_path).convert("RGB")

    classification, meta = classify_input_image(img, filename="false_color_sentinel.png")
    # Must be accepted for segmentation (VERIFIED_PROJECT_SAMPLE, VERIFIED_GEOSPATIAL_INPUT,
    # or USER_DECLARED_SATELLITE_UNVERIFIED) — NOT rejected as UNSUPPORTED_INPUT
    assert classification in (
        InputClassification.VERIFIED_PROJECT_SAMPLE,
        InputClassification.VERIFIED_GEOSPATIAL_INPUT,
        InputClassification.USER_DECLARED_SATELLITE_UNVERIFIED,
    ), f"Legitimate satellite tile incorrectly classified as {classification}"
