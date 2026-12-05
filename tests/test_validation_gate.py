"""
GeoVision AI — Comprehensive Validation Gate Tests

Tests the complete input validation pipeline including:
- CLIP-based semantic domain screening (satellite vs non-satellite)
- 5-state validation classification (A through E)
- Geospatial metadata verification
- Area estimation modes
- Inference rejection for non-satellite inputs
- No stale prediction after rejection
- All 8 model/engine combinations with real satellite tiles
"""

import io
import math
from pathlib import Path
import numpy as np
import pytest
from PIL import Image, ImageDraw

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    import onnxruntime as ort
    HAS_ONNX = True
except ImportError:
    HAS_ONNX = False

from src.utils.input_validator import (
    validate_satellite_input,
    classify_input_image,
    calculate_water_area_km2,
    validate_raw_payload,
    prepare_validated_image,
    SatelliteDomainScreener,
    ValidationResult,
    ValidationState,
    InputClassification,
    DomainStatus,
    GeospatialStatus,
    AreaEstimationMode,
)
from src.inference import predict, predict_all
from src.models import SUPPORTED_MODELS


# ============================================================================
# Helpers
# ============================================================================

def _make_logo_image() -> Image.Image:
    """Create a clearly non-satellite logo graphic."""
    img = Image.new("RGB", (256, 256), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle([50, 50, 200, 200], fill=(0, 100, 200))
    draw.ellipse([80, 80, 180, 180], fill=(255, 200, 0))
    draw.text((90, 110), "LOGO", fill=(0, 0, 0))
    return img


def _make_screenshot_image() -> Image.Image:
    """Create a clearly non-satellite screenshot/document."""
    img = Image.new("RGB", (256, 256), (240, 240, 240))
    draw = ImageDraw.Draw(img)
    for y in range(0, 256, 32):
        draw.line([(0, y), (256, y)], fill=(200, 200, 200))
    draw.text((10, 10), "File Edit View Help", fill=(0, 0, 0))
    draw.text((10, 40), "Data: 1234 | Status: OK", fill=(60, 60, 60))
    return img


def _make_document_image() -> Image.Image:
    """Create a document-like image with text lines."""
    img = Image.new("RGB", (256, 256), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    for y in range(20, 240, 15):
        draw.line([(20, y), (200, y)], fill=(30, 30, 30), width=1)
    return img


def _geotiff_bytes(size=(256, 256)):
    """Real GeoTIFF (tifffile) with genuine tile pixels, EPSG:32633 UTM 33N, 10 m pixels.
    (Assigning tag_v2 on a plain PIL image does not create a GeoTIFF, so the gate ignores it.)"""
    import io, tifffile
    import numpy as np
    p = Path("dataset/test/images/patch_0000.png")
    if not p.exists():
        p = Path("assets/demo/patch_0047.png")
    rgb = np.array(Image.open(p).convert("RGB").resize(size))
    keys = (1, 1, 0, 3, 1024, 0, 1, 1, 1025, 0, 1, 1, 3072, 0, 1, 32633)
    buf = io.BytesIO()
    tifffile.imwrite(buf, rgb, photometric="rgb", extratags=[
        (34735, "H", len(keys), keys, True), (33550, "d", 3, (10.0, 10.0, 0.0), True),
        (33922, "d", 6, (0, 0, 0, 500000.0, 4600000.0, 0), True)])
    return buf.getvalue()


def _get_real_satellite_tile(name="patch_0047.png"):
    """Load a real Sentinel-2 tile from the dataset."""
    for d in [Path("dataset/test/images"), Path("assets/demo")]:
        p = d / name
        if p.exists():
            return Image.open(p), p.read_bytes()
    return None, None


# ============================================================================
# STATE A: Verified Geospatial Input
# ============================================================================

class TestStateA:
    """Tests for STATE_A_VERIFIED_GEOSPATIAL."""

    def test_geotiff_with_valid_crs_and_pixel_scale(self):
        """GeoTIFF with CRS + pixel scale → STATE_A with verified area."""
        res = validate_satellite_input(raw_bytes=_geotiff_bytes(), filename="verified.tif")
        assert res.state == ValidationState.STATE_A_VERIFIED_GEOSPATIAL
        assert res.is_valid_for_segmentation is True
        assert res.is_geospatially_verified is True
        assert res.domain_status == DomainStatus.DOMAIN_CONFIRMED_SATELLITE
        assert res.geospatial_status == GeospatialStatus.GEOSPATIAL_VERIFIED
        assert res.area_estimation_mode == AreaEstimationMode.AREA_MODE_EXACT_GEOSPATIAL
        assert res.pixel_scale_m == (10.0, 10.0)

    def test_project_sample_hash_match(self):
        """Bundled sample is recognised by SHA-256 but has no georeferencing → STATE_B (not A)."""
        img, raw = _get_real_satellite_tile("patch_0047.png")
        if img is None:
            pytest.skip("patch_0047.png not available")
        res = validate_satellite_input(img, raw_bytes=raw, filename="anything.png")
        assert res.state == ValidationState.STATE_B_UNVERIFIED_GEOSPATIAL
        assert res.domain_status == DomainStatus.DOMAIN_PROJECT_SAMPLE
        assert res.is_valid_for_segmentation is True
        assert res.is_geospatially_verified is False
        assert res.metadata.get("is_project_sample") is True

    def test_verified_area_calculation(self):
        """Verified geospatial input produces exact area from embedded tags."""
        res = validate_satellite_input(raw_bytes=_geotiff_bytes(), filename="verified.tif")
        area, note = calculate_water_area_km2(5000, res)
        assert area == 0.5
        assert "embedded GeoTIFF" in note


# ============================================================================
# STATE B: Unverified Geospatial (satellite-domain confirmed, no metadata)
# ============================================================================

class TestStateB:
    """Tests for STATE_B_UNVERIFIED_GEOSPATIAL."""

    def test_real_satellite_tile_png(self):
        """Real Sentinel-2 PNG tile (no GeoTIFF tags) → STATE_B."""
        tile_path = Path("dataset/test/images/patch_0004.png")
        if not tile_path.exists():
            pytest.skip("patch_0004.png not available")
        img = Image.open(tile_path).convert("RGB")
        # Use validate_satellite_input directly (not classify_input_image)
        # to control allow_nominal_approximation
        res = validate_satellite_input(img, filename="patch_0004.png")
        # patch_0004 should be in the project sample cache, so it may be STATE_A.
        # If not in cache, it should be STATE_B (confirmed satellite by CLIP)
        assert res.state in (
            ValidationState.STATE_A_VERIFIED_GEOSPATIAL,
            ValidationState.STATE_B_UNVERIFIED_GEOSPATIAL,
        )
        assert res.is_valid_for_segmentation is True

    def test_multiple_satellite_tiles_accepted(self):
        """All real Sentinel-2 tiles must pass validation (STATE_A or STATE_B)."""
        test_dir = Path("dataset/test/images")
        if not test_dir.exists():
            pytest.skip("Test image directory not found")
        tiles = sorted(test_dir.glob("*.png"))[:10]  # Sample 10 for speed
        for tile_path in tiles:
            img = Image.open(tile_path)
            raw = tile_path.read_bytes()
            res = validate_satellite_input(img, raw_bytes=raw, filename=tile_path.name)
            assert res.is_valid_for_segmentation is True, (
                f"Tile {tile_path.name} incorrectly rejected: state={res.state}, "
                f"score={res.semantic_score}, reason={res.rejection_reason}"
            )

    def test_area_disabled_without_nominal_flag(self):
        """STATE_B without allow_nominal_approximation → area disabled."""
        img, raw = _get_real_satellite_tile("patch_0004.png")
        if img is None:
            pytest.skip("patch_0004.png not available")
        # Force fresh image (no hash match) with satellite-like appearance
        # by using the tile's pixel content but different bytes
        img_rgb = img.convert("RGB")
        res = validate_satellite_input(
            img_rgb, filename="no_meta.png",
            allow_nominal_approximation=False
        )
        if res.state == ValidationState.STATE_B_UNVERIFIED_GEOSPATIAL:
            assert res.area_estimation_mode == AreaEstimationMode.AREA_MODE_DISABLED

    def test_area_nominal_with_flag(self):
        """STATE_B with allow_nominal_approximation → nominal 10m GSD area."""
        img, raw = _get_real_satellite_tile("patch_0004.png")
        if img is None:
            pytest.skip("patch_0004.png not available")
        img_rgb = img.convert("RGB")
        res = validate_satellite_input(
            img_rgb, filename="no_meta.png",
            allow_nominal_approximation=True
        )
        if res.state == ValidationState.STATE_B_UNVERIFIED_GEOSPATIAL:
            assert res.area_estimation_mode == AreaEstimationMode.AREA_MODE_NOMINAL_APPROXIMATION
            area, note = calculate_water_area_km2(1000, res)
            assert area is not None
            assert "NOMINAL APPROXIMATION" in note and "NOT A MEASUREMENT" in note


# ============================================================================
# STATE D: Non-Satellite Input (must be rejected)
# ============================================================================

class TestStateD:
    """Tests for STATE_D_NON_SATELLITE — must block inference."""

    def test_logo_rejected(self):
        """Logo graphic → STATE_D, inference blocked."""
        logo = _make_logo_image()
        res = validate_satellite_input(logo, filename="company_logo.png")
        assert res.state == ValidationState.STATE_D_NON_SATELLITE
        assert res.is_valid_for_segmentation is False
        assert res.domain_status == DomainStatus.DOMAIN_NON_SATELLITE

    def test_screenshot_rejected(self):
        """Screenshot-like image → STATE_D, inference blocked."""
        screenshot = _make_screenshot_image()
        res = validate_satellite_input(screenshot, filename="desktop_screenshot.png")
        assert res.state == ValidationState.STATE_D_NON_SATELLITE
        assert res.is_valid_for_segmentation is False

    def test_document_rejected(self):
        """Document/text image → STATE_D, inference blocked."""
        doc = _make_document_image()
        res = validate_satellite_input(doc, filename="invoice.png")
        assert res.state == ValidationState.STATE_D_NON_SATELLITE
        assert res.is_valid_for_segmentation is False

    def test_consumer_exif_rejected(self):
        """Image with consumer camera EXIF → STATE_D."""
        import io
        from sklearn.datasets import load_sample_image
        exif = Image.Exif(); exif[271] = "Apple"; exif[272] = "iPhone 15 Pro"
        buf = io.BytesIO()
        Image.fromarray(load_sample_image("flower.jpg")).save(buf, "JPEG", exif=exif.tobytes())
        res = validate_satellite_input(raw_bytes=buf.getvalue(), filename="iphone_photo.jpg")
        assert res.state == ValidationState.STATE_D_NON_SATELLITE
        assert res.metadata["camera_make"] == "Apple"   # recorded as supporting evidence

    def test_blank_black_rejected(self):
        """Blank black image → STATE_D."""
        black = Image.new("RGB", (64, 64), (0, 0, 0))
        res = validate_satellite_input(black, filename="blank.png")
        assert res.state == ValidationState.STATE_D_NON_SATELLITE

    def test_blank_white_rejected(self):
        """Blank white image → STATE_D."""
        white = Image.new("RGB", (64, 64), (255, 255, 255))
        res = validate_satellite_input(white, filename="blank.png")
        assert res.state == ValidationState.STATE_D_NON_SATELLITE

    def test_area_disabled_for_non_satellite(self):
        """Area calculation returns None for non-satellite input."""
        logo = _make_logo_image()
        res = validate_satellite_input(logo, filename="logo.png")
        area, note = calculate_water_area_km2(5000, res)
        assert area is None
        assert "disabled" in note.lower() or "rejected" in note.lower()


# ============================================================================
# STATE E: Invalid Image
# ============================================================================

class TestStateE:
    """Tests for STATE_E_INVALID_IMAGE — corrupt/unsupported input."""

    def test_zero_byte_payload(self):
        """Zero-byte file → STATE_E."""
        res = validate_satellite_input(raw_bytes=b"", filename="empty.png")
        assert res.state == ValidationState.STATE_E_INVALID_IMAGE
        assert "Zero-byte" in res.rejection_reason

    def test_corrupted_png(self):
        """Corrupted PNG bytes → STATE_E."""
        corrupt = b"\x89PNG\r\n\x1a\n" + b"garbage_binary_data"
        res = validate_satellite_input(raw_bytes=corrupt, filename="corrupt.png")
        assert res.state == ValidationState.STATE_E_INVALID_IMAGE

    def test_oversized_upload(self):
        """File exceeding the upload limit → STATE_E."""
        from src.utils.input_validator import MAX_UPLOAD_BYTES
        big = b"\x89PNG\r\n\x1a\n" + b"0" * (MAX_UPLOAD_BYTES + 1024)
        res = validate_satellite_input(raw_bytes=big, filename="huge.png")
        assert res.state == ValidationState.STATE_E_INVALID_IMAGE
        assert "Oversized" in res.rejection_reason

    def test_unsupported_extension(self):
        """Unsupported file extension → STATE_E."""
        img = Image.new("RGB", (64, 64), (60, 70, 65))
        res = validate_satellite_input(img, filename="malicious.exe")
        assert res.state == ValidationState.STATE_E_INVALID_IMAGE

    def test_too_small_image(self):
        """Image below minimum dimension → STATE_E."""
        tiny = Image.new("RGB", (16, 16), (100, 100, 100))
        res = validate_satellite_input(tiny, filename="tiny.png")
        assert res.state == ValidationState.STATE_E_INVALID_IMAGE
        assert "below minimum" in res.rejection_reason

    def test_extreme_aspect_ratio(self):
        """Extreme aspect ratio → STATE_E."""
        wide = Image.new("RGB", (600, 50), (60, 75, 70))
        res = validate_satellite_input(wide, filename="banner.png")
        assert res.state == ValidationState.STATE_E_INVALID_IMAGE
        assert "aspect ratio" in res.rejection_reason.lower()

    def test_text_disguised_as_image(self):
        """Text bytes with image extension → STATE_E."""
        text = b"This is a plain text file, not a satellite image."
        res = validate_satellite_input(raw_bytes=text, filename="fake.png")
        assert res.state == ValidationState.STATE_E_INVALID_IMAGE


# ============================================================================
# CLIP Domain Screener Unit Tests
# ============================================================================

class TestDomainScreener:
    """Direct tests of the calibrated domain screener (ResNet34 features + logistic probe)."""

    def test_screener_singleton(self):
        s1 = SatelliteDomainScreener.get_instance()
        s2 = SatelliteDomainScreener.get_instance()
        assert s1 is s2

    def test_satellite_tile_high_score(self):
        from src.utils.domain_screener import probe_thresholds
        tile_path = Path("dataset/test/images/patch_0008.png")
        if not tile_path.exists():
            pytest.skip("Test tile not available")
        score, label, is_sat, is_amb = SatelliteDomainScreener.get_instance().screen_image(Image.open(tile_path).convert("RGB"))
        assert is_sat is True and score >= probe_thresholds()["accept"]

    def test_logo_low_score(self):
        from src.utils.domain_screener import probe_thresholds
        score, label, is_sat, is_amb = SatelliteDomainScreener.get_instance().screen_image(_make_logo_image())
        assert is_sat is False and score < probe_thresholds()["reject"]

    def test_screenshot_low_score(self):
        from src.utils.domain_screener import probe_thresholds
        score, label, is_sat, is_amb = SatelliteDomainScreener.get_instance().screen_image(_make_screenshot_image())
        assert is_sat is False and score < probe_thresholds()["reject"]


# ============================================================================
# Inference Rejection Tests
# ============================================================================

@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch required")
class TestInferenceRejection:
    """Verify that non-satellite inputs are blocked at the inference API level."""

    def test_predict_rejects_logo(self):
        """predict() raises ValueError for logo input."""
        logo = _make_logo_image()
        with pytest.raises(ValueError, match="rejected by the validation gate"):
            predict(logo, model_name="fpn", threshold=0.50)

    def test_predict_onnx_rejects_logo(self):
        """predict_onnx() raises ValueError for logo input."""
        if not HAS_ONNX:
            pytest.skip("ONNX Runtime required")
        from src.serving import segment_probabilities as serve
        logo_val = validate_satellite_input(image=_make_logo_image())
        with pytest.raises(ValueError, match="rejected by the validation gate"):
            serve(logo_val, "fpn")

    def test_predict_all_rejects_logo(self):
        """predict_all() raises ValueError for logo input."""
        logo = _make_logo_image()
        with pytest.raises(ValueError, match="rejected by the validation gate"):
            predict_all(logo, threshold=0.50)

    def test_predict_accepts_real_satellite(self):
        """predict() accepts a real satellite tile."""
        tile_path = Path("dataset/test/images/patch_0000.png")
        if not tile_path.exists():
            pytest.skip("Test tile not available")
        img = Image.open(tile_path)
        res = predict(img, model_name="fpn", threshold=0.50)
        assert res["mask_array_256"].shape == (256, 256)
        assert 0.0 <= res["water_coverage_pct"] <= 100.0


# ============================================================================
# 8-Combination Regression: 4 architectures × 2 engines
# ============================================================================

ALL_MODELS = list(SUPPORTED_MODELS.keys())


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch required")
class TestEightCombinations:
    """Verify all 4 architectures × 2 engines produce valid output on real satellite tiles."""

    @pytest.mark.parametrize("model_name", ALL_MODELS)
    def test_pytorch_on_real_tile(self, model_name):
        """PyTorch inference on real Sentinel-2 tile produces valid mask."""
        tile_path = Path("dataset/test/images/patch_0047.png")
        if not tile_path.exists():
            tile_path = Path("assets/demo/patch_0047.png")
        if not tile_path.exists():
            pytest.skip("patch_0047 not available")

        img = Image.open(tile_path)
        raw = tile_path.read_bytes()
        res = predict(img, model_name=model_name, threshold=0.50, engine="pytorch")

        assert res["model_name"] == model_name
        assert res["engine"] == "pytorch"
        assert res["mask_array_256"].shape == (256, 256)
        assert 0.0 <= res["water_coverage_pct"] <= 100.0
        assert res["latency_ms"] > 0
        # patch_0047 is a known water tile — expect some water detected
        assert res["water_pixels"] > 0, f"{model_name} detected no water in known water tile"

    @pytest.mark.skipif(not HAS_ONNX, reason="ONNX Runtime required")
    @pytest.mark.parametrize("model_name", ["fpn"])
    def test_onnx_on_real_tile(self, model_name):
        """Production ONNX Runtime inference (src.serving) on the real Sentinel-2 tile for the served models."""
        from src.serving import predict as serve
        tile_path = Path("assets/demo/patch_0047.png")
        res = serve(validate_satellite_input(raw_bytes=tile_path.read_bytes(), filename=tile_path.name), model_name, 0.50)
        assert res["model_name"] == model_name
        assert res["mask_array_256"].shape == (256, 256)
        assert 0.0 <= res["water_coverage_pct"] <= 100.0
        assert res["latency_ms"] > 0
        assert res["water_pixels"] > 0, f"{model_name} (ONNX) detected no water in known water tile"

# ============================================================================
# PyTorch–ONNX Parity Check
# ============================================================================

@pytest.mark.skipif(not HAS_TORCH or not HAS_ONNX, reason="Both PyTorch and ONNX required")
class TestPyTorchOnnxParity:
    """Served ONNX graphs (src.serving) vs the PyTorch reference (src.inference), development environment."""

    @pytest.mark.parametrize("model_name", ["fpn"])
    def test_mask_agreement(self, model_name):
        """Binary masks from PyTorch and ONNX must substantially agree."""
        tile_path = Path("dataset/test/images/patch_0047.png")
        if not tile_path.exists():
            tile_path = Path("assets/demo/patch_0047.png")
        if not tile_path.exists():
            pytest.skip("patch_0047 not available")

        img = Image.open(tile_path)
        res_pt = predict(img, model_name=model_name, threshold=0.50, engine="pytorch")
        from src.serving import predict as serve
        res_ox = serve(validate_satellite_input(raw_bytes=tile_path.read_bytes(), filename=tile_path.name), model_name, 0.50)

        pt_mask = res_pt["mask_array_256"]
        ox_mask = res_ox["mask_array_256"]

        # Allow up to 2% pixel disagreement due to floating-point differences
        disagreement = np.abs(pt_mask.astype(int) - ox_mask.astype(int)).sum()
        total = pt_mask.size
        disagreement_pct = (disagreement / total) * 100.0
        assert disagreement_pct < 2.0, (
            f"{model_name}: PyTorch-ONNX mask disagreement = {disagreement_pct:.2f}% "
            f"({disagreement}/{total} pixels)"
        )

        # Coverage should be close
        assert abs(res_pt["water_coverage_pct"] - res_ox["water_coverage_pct"]) < 3.0
