"""
2026-12-05 production-app simplification: single model / single engine, no repeated metadata banner, no nominal
10 m area, pixel-based coverage, metadata expander, downloads, internal PyTorch fallback. All predictions come from
the real model on genuine dataset tiles (dataset/val) and transformations of them; nothing is mocked except the
artifact resolver in the fallback test.
"""
import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
VAL = ROOT / "dataset/val"


def _water(stem):
    return int((np.asarray(Image.open(VAL / "masks" / f"{stem}.png").convert("L")) >= 128).sum())


STEMS = sorted(p.stem for p in (VAL / "masks").glob("*.png")) if (VAL / "masks").exists() else []
POS = max(STEMS, key=_water) if STEMS else None
EMPTY = next((s for s in STEMS if _water(s) == 0), None)


def _require_val_dataset():
    if POS is None or EMPTY is None:
        pytest.skip("dataset/val split not present in this environment")


def _bytes(arr, fmt, **kw):
    b = io.BytesIO(); Image.fromarray(arr).save(b, fmt, **kw); return b.getvalue()


def _rgb(stem):
    return np.asarray(Image.open(VAL / "images" / f"{stem}.png").convert("RGB"))


def _app_with(name, raw, mime, confirm=False):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=300); at.run()
    at.file_uploader(key="uploader").set_value((name, raw, mime)); at.run()
    if confirm:
        [c for c in at.checkbox if c.key and c.key.startswith("confirm_")][0].check().run()
    at.button[0].click().run()
    assert not at.exception, at.exception
    return at


def _metric(at, label):
    return next((m.value for m in at.metric if m.label == label), None)


def _all_text(at):
    parts = []
    for coll in (at.markdown, at.caption, at.info, at.warning, at.error, at.success):
        parts += [x.value for x in coll]
    return "\n".join(parts)


BANNER = ("User-Declared Satellite", "Nominal Approximation Mode", "nominal 10m GSD applied")


def test_banner_text_is_gone_from_source():
    src = (ROOT / "app.py").read_text()
    assert not any(b in src for b in BANNER)


@pytest.mark.parametrize("fmt,name,mime", [("JPEG", "scene.jpg", "image/jpeg"), ("PNG", "scene.png", "image/png")])
def test_rgb_upload_positive_tile_nonempty_no_banner_no_area(fmt, name, mime):
    _require_val_dataset()
    at = _app_with(name, _bytes(_rgb(POS), fmt, **({"quality": 90} if fmt == "JPEG" else {})), mime)
    cov = float(_metric(at, "Predicted water coverage").rstrip("%"))
    assert cov > 10.0                                                       # genuine non-empty prediction
    assert _metric(at, "Water area") == "Unavailable"
    text = _all_text(at)
    assert not any(b in text for b in BANNER) and "nominal" not in _metric(at, "Water area").lower()
    assert not at.warning                                                   # normal-brightness tile: no banner at all
    assert [e.label for e in at.expander].count("Image Metadata & Measurement Assumptions") == 1
    assert [e.label for e in at.expander].count("Verified model performance") == 1
    assert "Methodology and limitations" not in [e.label for e in at.expander]
    table = " ".join(str(t.value.values) for t in at.table)
    assert "Pixel accuracy" in table and "0.974 ± 0.005" in table and "91.56%" in table
    assert "Ordinary RGB image without georeferencing" in table and "User-provided image" in table
    assert len(at.get("download_button")) == 2
    assert not at.tabs and not at.selectbox and not at.radio and not at.slider


def test_empty_water_tile_predicts_zero_honestly():
    _require_val_dataset()
    at = _app_with("empty.png", _bytes(_rgb(EMPTY), "PNG"), "image/png")
    assert _metric(at, "Predicted water coverage") == "0.00%"
    assert _metric(at, "Water pixels detected") == "0 px"


def test_bright_image_gets_one_explicit_reliability_warning():
    _require_val_dataset()
    rgb = _rgb(POS); lo, hi = np.percentile(rgb, (1, 99))
    bright = np.clip((rgb.astype(np.float32) - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)
    at = _app_with("bright.png", _bytes(bright, "PNG"), "image/png", confirm=True)
    w = [x.value for x in at.warning if "brighter than the imagery the model was trained on" in x.value]
    assert len(w) == 1
    assert float(_metric(at, "Predicted water coverage").rstrip("%")) < 1.0   # the documented limitation, not hidden


def test_geotiff_reports_crs_gsd_and_measured_area():
    _require_val_dataset()
    import tifffile
    dn = np.rint(_rgb(POS).astype(np.float32) / 255 * 10000).astype(np.uint16)
    keys = (1, 1, 0, 3, 1024, 0, 1, 1, 1025, 0, 1, 1, 3072, 0, 1, 32633)
    b = io.BytesIO()
    tifffile.imwrite(b, dn, photometric="rgb", extratags=[(34735, "H", len(keys), keys, True), (33550, "d", 3, (10.0, 10.0, 0.0), True),
                                                          (33922, "d", 6, (0, 0, 0, 500000.0, 3100000.0, 0), True)])
    at = _app_with("scene.tif", b.getvalue(), "image/tiff")
    table = " ".join(str(t.value.values) for t in at.table)
    assert "EPSG:32633" in table and "10 m × 10 m" in table and "Georeferenced raster" in table
    area = _metric(at, "Water area"); assert area.endswith("km²")
    water_px = int(_metric(at, "Water pixels detected").split(" px")[0].replace(",", ""))
    assert abs(float(area.split()[0]) - water_px * 100 / 1e6) < 1e-3     # 10 m x 10 m pixels from the file's own tags


def test_pytorch_fallback_matches_onnx(monkeypatch):
    _require_val_dataset()
    pytest.importorskip("torch")
    import src.serving as srv
    from src.utils.artifacts import ArtifactError
    from src.utils.input_validator import validate_satellite_input
    v = validate_satellite_input(raw_bytes=_bytes(_rgb(POS), "PNG"), filename="pos.png")
    p_onnx, _, eng_onnx = srv.segment_with_fallback(v, "fpn")
    assert eng_onnx == srv.ENGINE_NAME

    def broken(name):
        raise ArtifactError("simulated missing ONNX artifact")
    monkeypatch.setattr(srv, "get_session", broken)
    p_pt, _, eng_pt = srv.segment_with_fallback(v, "fpn")
    assert eng_pt == srv.FALLBACK_ENGINE_NAME
    assert float(np.abs(p_onnx - p_pt).max()) < 1e-4


def test_fallback_never_bypasses_the_input_gate():
    import src.serving as srv
    with pytest.raises(srv.InputNotValidatedError):
        srv.segment_with_fallback(None, "fpn")


def test_production_app_runs_onnx_only_without_torch():
    """The deployed runtime (requirements.txt) has no PyTorch: run the whole app in a fresh process where importing
    torch fails, on the bundled tile and on an upload, and check the ONNX engine produced the result."""
    import subprocess, sys, textwrap
    code = textwrap.dedent(f'''
        import sys, io
        sys.modules["torch"] = None; sys.modules["torchvision"] = None     # any torch import now raises ImportError
        from streamlit.testing.v1 import AppTest
        at = AppTest.from_file(r"{ROOT / 'app.py'}", default_timeout=300); at.run()
        at.button[0].click().run(); assert not at.exception, at.exception
        cov = next(m.value for m in at.metric if m.label == "Predicted water coverage")
        assert any("Engine used: ONNX Runtime (CPU)" in c.value for c in at.caption)
        print("OK", cov)
    ''')
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=str(ROOT), timeout=600)
    assert r.returncode == 0 and "OK" in r.stdout, r.stdout[-2000:] + r.stderr[-2000:]
