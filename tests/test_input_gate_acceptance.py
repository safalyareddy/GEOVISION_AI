"""
Acceptance tests for the satellite-input validation gate and its enforcement in the app.

Numbered to match the 18 acceptance requirements in reports/input_validation/INPUT_VALIDATION_REPORT.md.
Images used: genuine project Sentinel-2 tiles (dataset/), real GeoTIFFs written with tifffile from those
tiles, scikit-learn's bundled sample photographs, and synthetic logos / documents / screenshots / noise.
UI tests drive the real app.py with streamlit.testing.v1.AppTest.
"""

import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from src.utils.input_validator import (
    validate_satellite_input,
    calculate_water_area_km2,
    ValidationState,
    DomainStatus,
    GeospatialStatus,
    REJECTION_MESSAGE,
)

ROOT = Path(__file__).resolve().parents[1]
TEST_TILES = sorted((ROOT / "dataset/test/images").glob("*.png"))
SAMPLE = ROOT / "assets/demo/patch_0047.png"
MODELS = ["fpn", "unet_plusplus", "deeplabv3_plus", "segformer"]


# ----------------------------------------------------------------------------- helpers
def _png(img: Image.Image) -> bytes:
    b = io.BytesIO(); img.save(b, "PNG"); return b.getvalue()


def _jpeg(img: Image.Image, q=90, exif=None) -> bytes:
    b = io.BytesIO()
    img.convert("RGB").save(b, "JPEG", quality=q, **({"exif": exif} if exif else {}))
    return b.getvalue()


def _flower() -> Image.Image:
    from sklearn.datasets import load_sample_image
    return Image.fromarray(load_sample_image("flower.jpg"))


def _whatsapp(img: Image.Image) -> bytes:
    """Messenger-style re-encode: EXIF stripped, long side 1280, JPEG quality 70."""
    s = 1280 / max(img.size)
    if s < 1:
        img = img.resize((int(img.width * s), int(img.height * s)), Image.BILINEAR)
    return _jpeg(img, q=70)


def _logo() -> Image.Image:
    img = Image.new("RGB", (512, 512), (250, 250, 245)); d = ImageDraw.Draw(img)
    d.ellipse([120, 80, 390, 350], fill=(220, 40, 90)); d.rectangle([180, 380, 330, 430], fill=(30, 30, 30))
    d.text((190, 450), "FLOWER SHOP", fill=(20, 20, 20))
    return img


def _document() -> Image.Image:
    img = Image.new("RGB", (612, 792), "white"); d = ImageDraw.Draw(img)
    for y in range(40, 760, 18):
        d.text((50, y), "Quarterly report: revenue, analysis, status, notes and figures", fill=(25, 25, 25))
    return img


def _screenshot() -> Image.Image:
    img = Image.new("RGB", (1280, 800), (245, 246, 248)); d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 1280, 40], fill=(50, 54, 62)); d.rectangle([0, 40, 220, 800], fill=(230, 232, 236))
    for k in range(6):
        x, y = 260 + (k % 3) * 330, 80 + (k // 3) * 240
        d.rectangle([x, y, x + 300, y + 200], fill="white", outline=(200, 200, 205))
        d.text((x + 12, y + 12), "Dashboard panel", fill=(20, 20, 20))
    return img


def _gaussian_noise() -> Image.Image:
    # Same generator as the calibration corpus item neg_noise_gauss_3 (held-out, scored ambiguous)
    r = np.random.default_rng(103)
    return Image.fromarray(np.clip(r.normal(128, 40, (256, 256, 3)), 0, 255).astype(np.uint8))


def _geotiff(epsg=32633, px=10.0):
    import tifffile
    tile_p = TEST_TILES[0] if TEST_TILES else SAMPLE
    rgb = np.array(Image.open(tile_p).convert("RGB"))
    keys = (1, 1, 0, 3, 1024, 0, 1, 1, 1025, 0, 1, 1, 3072, 0, 1, epsg)
    b = io.BytesIO()
    tifffile.imwrite(b, rgb, photometric="rgb", extratags=[
        (34735, "H", len(keys), keys, True), (33550, "d", 3, (px, px, 0.0), True),
        (33922, "d", 6, (0, 0, 0, 500000.0, 4600000.0, 0), True)])
    return b.getvalue()


def _v(raw, name="upload.png", **kw):
    return validate_satellite_input(raw_bytes=raw, filename=name, **kw)


# ----------------------------------------------------------------------------- 1-3 positives
def test_01_bundled_sentinel2_sample_accepted():
    r = _v(SAMPLE.read_bytes(), SAMPLE.name)
    assert r.is_valid_for_segmentation
    assert r.state == ValidationState.STATE_B_UNVERIFIED_GEOSPATIAL
    assert r.domain_status == DomainStatus.DOMAIN_PROJECT_SAMPLE
    assert not r.is_geospatially_verified and r.crs_info is None


@pytest.mark.parametrize("tile", TEST_TILES[::5], ids=lambda p: p.stem)
@pytest.mark.parametrize("fmt", ["png", "jpeg"])
def test_02_genuine_tiles_without_georeferencing_accepted_unverified(tile, fmt):
    img = Image.open(tile).convert("RGB")
    raw = _png(img.resize((img.width + 1, img.height))) if fmt == "png" else _jpeg(img)   # +1 px: not the sample hash
    r = _v(raw, f"{tile.stem}.{fmt}")
    assert r.state == ValidationState.STATE_B_UNVERIFIED_GEOSPATIAL, (r.state, r.semantic_score, r.rejection_reason)
    assert r.geospatial_status == GeospatialStatus.GEOSPATIAL_UNVERIFIED
    assert calculate_water_area_km2(np.ones((r.original_size[1], r.original_size[0])), r)[0] is None


def test_03_georeferenced_geotiff_accepted_with_crs_and_transform():
    r = _v(_geotiff(), "scene.tif")
    assert r.state == ValidationState.STATE_A_VERIFIED_GEOSPATIAL
    assert "EPSG:32633" in r.crs_info and r.pixel_scale_m == (10.0, 10.0)
    a, b, c, d, e, f = r.georeference.affine
    assert (a, b, c, d, e, f) == (10.0, 0.0, 500000.0, 0.0, -10.0, 4600000.0)
    area, note = calculate_water_area_km2(np.ones((256, 256)), r)
    assert area == pytest.approx(256 * 256 * 100 / 1e6)


# ----------------------------------------------------------------------------- 4-7 negatives
@pytest.mark.parametrize("name,raw", [
    ("04_flower_photo.jpg", lambda: _jpeg(_flower())),
    ("05_logo.png", lambda: _png(_logo())),
    ("06_whatsapp_flower.jpg", lambda: _whatsapp(_flower())),
    ("06_whatsapp_china.jpg", lambda: _whatsapp(Image.fromarray(__import__("sklearn.datasets", fromlist=["x"]).load_sample_image("china.jpg")))),
    ("07_screenshot.png", lambda: _png(_screenshot())),
    ("07_document.png", lambda: _png(_document())),
])
def test_04_to_07_ordinary_images_rejected(name, raw):
    r = _v(raw(), name)
    assert r.state == ValidationState.STATE_D_NON_SATELLITE, (name, r.state, r.semantic_score)
    assert not r.is_valid_for_segmentation
    assert r.status_message == REJECTION_MESSAGE


# ----------------------------------------------------------------------------- 8-10 invalid
@pytest.mark.parametrize("raw,needle", [
    (_png(Image.open(SAMPLE))[:300], "Corrupted or unreadable"),                       # truncated PNG
    (b"\x89PNG\r\n\x1a\n" + b"garbage" * 20, "Corrupted or unreadable"),
    (b"\xff\xd8\xff\xe0" + b"\x00" * 64, "Corrupted or unreadable"),                   # broken JPEG
])
def test_08_corrupt_images_rejected(raw, needle):
    r = _v(raw, "x.png")
    assert r.state == ValidationState.STATE_E_INVALID_IMAGE and needle in r.rejection_reason


def test_09_unsupported_images_rejected():
    gif = io.BytesIO(); Image.open(SAMPLE).convert("P").save(gif, "GIF")
    assert _v(gif.getvalue(), "a.gif").state == ValidationState.STATE_E_INVALID_IMAGE
    assert _v(_png(Image.open(SAMPLE).convert("L")), "gray.png").state == ValidationState.STATE_E_INVALID_IMAGE
    import tifffile
    b = io.BytesIO(); tifffile.imwrite(b, np.full((64, 64), 500, np.uint16))
    r = _v(b.getvalue(), "band.tif")
    assert r.state == ValidationState.STATE_E_INVALID_IMAGE and "Single-band" in r.rejection_reason


@pytest.mark.parametrize("raw,needle", [
    (b"", "Zero-byte"),
    (_png(Image.new("RGB", (16, 16), (40, 50, 30))), "below minimum"),
    (_png(Image.new("RGB", (400, 40), (40, 50, 30))), "Extreme aspect ratio"),
    (_png(Image.new("RGB", (1, 1))), "below minimum"),
])
def test_10_small_or_malformed_images_handled_safely(raw, needle):
    r = _v(raw, "x.png")
    assert r.state == ValidationState.STATE_E_INVALID_IMAGE and needle in r.rejection_reason


# ----------------------------------------------------------------------------- 11 ambiguous policy
def test_11_ambiguous_input_requires_explicit_confirmation():
    raw = _png(_gaussian_noise())
    r = _v(raw, "noise.png")
    assert r.state == ValidationState.STATE_C_AMBIGUOUS_INPUT
    assert not r.is_valid_for_segmentation and r.requires_user_confirmation
    r2 = _v(raw, "noise.png", operator_confirmed_exploratory=True)
    assert r2.is_valid_for_segmentation and r2.user_confirmed
    assert r2.domain_status == DomainStatus.DOMAIN_USER_CONFIRMED          # never "confirmed satellite"
    assert r2.state == ValidationState.STATE_C_AMBIGUOUS_INPUT and not r2.is_geospatially_verified
    assert "NOT independently confirmed" in r2.status_message


# ----------------------------------------------------------------------------- 12 no inference after rejection
def test_12_no_model_is_touched_after_rejection(monkeypatch):
    import src.inference as inf
    import src.serving as srv

    def boom(*a, **k):
        raise AssertionError("a model was loaded for a rejected input")
    monkeypatch.setattr(inf, "load_model", boom)          # PyTorch reference (development)
    monkeypatch.setattr(srv, "get_session", boom)         # ONNX Runtime (production)
    for raw in [_jpeg(_flower()), _png(_logo()), b"not an image"]:
        val = _v(raw, "x.png")
        for m in ("fpn",):
            with pytest.raises(srv.InputNotValidatedError):
                srv.segment_probabilities(val, m)
        with pytest.raises(inf.InputNotValidatedError):
            inf.segment_probabilities(val, "fpn")
        with pytest.raises(inf.InputNotValidatedError):
            inf.predict(val, model_name="fpn")
    with pytest.raises(inf.InputNotValidatedError):
        inf.predict(_flower(), model_name="fpn", validate=False)      # the old bypass is refused


# ----------------------------------------------------------------------------- 13-15, 18 UI / session state
def _app(run_sample=True):
    """Open the app; by default press Run on the bundled sample (nothing is inferred on page open)."""
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=300)
    at.run()
    assert not at.exception, at.exception
    assert not any(m.label == "Predicted water coverage" for m in at.metric)   # no automatic inference
    assert not at.session_state["prob_cache"]
    if run_sample:
        at.button[0].click().run()
        assert not at.exception, at.exception
    return at


def _metric(at, label):
    for m in at.metric:
        if m.label == label:
            return m.value
    return None


def test_14_sample_checkbox_uses_bundled_sample_and_runs():
    at = _app()
    assert at.checkbox(key="use_sample").value is True
    assert any("Bundled project dataset tile" in c.value for c in at.caption)
    assert _metric(at, "Predicted water coverage") is not None
    assert _metric(at, "Water area") == "Unavailable"            # no georeferencing; no nominal pixel size is assumed


def test_13_no_stale_prediction_after_rejected_upload():
    at = _app()
    assert _metric(at, "Predicted water coverage") is not None          # sample prediction on screen
    at.file_uploader(key="uploader").set_value(("logo.png", _png(_logo()), "image/png"))
    at.run()
    assert not at.exception, at.exception
    assert at.checkbox(key="use_sample").value is False                 # upload takes over
    assert any(REJECTION_MESSAGE in e.value for e in at.error)
    assert _metric(at, "Predicted water coverage") is None              # nothing stale on screen
    assert at.session_state["prob_cache"] == {}


def test_15_upload_takes_precedence_when_sample_off():
    at = _app()
    if len(TEST_TILES) > 3:
        tile = Image.open(TEST_TILES[3]).convert("RGB")
    else:
        s = Image.open(SAMPLE).convert("RGB")
        tile = s.resize((s.width + 1, s.height))
    at.file_uploader(key="uploader").set_value(("scene.jpg", _jpeg(tile), "image/jpeg"))
    at.run()
    assert at.checkbox(key="use_sample").value is False
    assert any("scene.jpg" in c.value and "User-provided image" in c.value for c in at.caption)
    assert not at.warning                                                # no per-image banner for a normal tile
    assert any(e.label == "Image Metadata & Measurement Assumptions" for e in at.expander)
    at.checkbox(key="use_sample").check().run()                          # re-ticking switches back to the sample
    assert any("Bundled project dataset tile" in c.value for c in at.caption)


def test_18_fixed_production_threshold_and_no_public_model_controls():
    """2026-12-05 UI simplification: the threshold is the verified production value (0.5), not user-adjustable;
    no model, engine or threshold control is exposed. A rerun reuses the cached prediction (no re-inference)."""
    at = _app()
    sha = at.session_state["active_input_sha"]
    assert not at.slider and not at.selectbox and not at.radio and not at.tabs
    assert any("τ = 0.50 (fixed production value)" in c.value for c in at.caption)
    n_cached = len(at.session_state["prob_cache"]); cov = _metric(at, "Predicted water coverage")
    at.run()
    assert at.session_state["active_input_sha"] == sha and len(at.session_state["prob_cache"]) == n_cached
    assert _metric(at, "Predicted water coverage") == cov


def test_11b_ambiguous_upload_blocked_until_confirmed_in_ui():
    at = _app()
    at.file_uploader(key="uploader").set_value(("noise.png", _png(_gaussian_noise()), "image/png"))
    at.run()
    assert any("not recognised as satellite" in w.value for w in at.warning)
    assert _metric(at, "Predicted water coverage") is None
    sha12 = at.session_state["active_input_sha"]
    assert sha12 is None                                               # not valid -> no active input
    confirm = [c for c in at.checkbox if c.key and c.key.startswith("confirm_")][0]
    confirm.check().run()
    at.button[0].click().run()
    assert not at.exception, at.exception
    assert _metric(at, "Predicted water coverage") is not None
    assert "recorded as your confirmation, not as verification" in confirm.label


def test_03b_geotiff_upload_shows_crs_and_measured_area():
    at = _app()
    at.file_uploader(key="uploader").set_value(("scene.tif", _geotiff(), "image/tiff"))
    at.run()
    assert any("EPSG:32633" in str(t.value.values) for t in at.table)     # metadata expander
    at.button[0].click().run()
    area = _metric(at, "Water area")
    assert area is not None and area.endswith("km²") and "nominal" not in area


# ----------------------------------------------------------------------------- 16-17 eight combinations
@pytest.mark.parametrize("model", ["fpn"])
def test_16_17_served_models_onnx_runtime(model):
    """Production path: the single served model through ONNX Runtime (src.serving). The four research
    architectures are exercised with the PyTorch reference in tests/test_four_model_validation.py."""
    from src.serving import segment_probabilities, summarize_prediction
    for tile in TEST_TILES[:3]:
        val = _v(tile.read_bytes(), tile.name)
        probs, latency = segment_probabilities(val, model)
        assert probs.shape == (256, 256) and probs.dtype == np.float32
        assert np.isfinite(probs).all() and probs.min() >= 0 and probs.max() <= 1
        out = summarize_prediction(val, probs, 0.5)
        assert out["binary_mask"].shape == (256, 256) and set(np.unique(out["binary_mask"])) <= {0, 1}
        assert latency > 0


def test_18b_threshold_semantics_are_monotone_and_consistent():
    from src.inference import segment_probabilities, threshold_to_masks
    val = _v(SAMPLE.read_bytes(), SAMPLE.name)
    probs, _ = segment_probabilities(val, "fpn")
    prev = None
    for t in [0.1, 0.3, 0.5, 0.7, 0.9]:
        m256, full = threshold_to_masks(probs, t, val.original_size)
        assert np.array_equal(m256, (probs >= t).astype(np.uint8))
        if prev is not None:
            assert m256.sum() <= prev
        prev = m256.sum()
