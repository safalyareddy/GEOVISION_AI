"""
Production serving runtime (src/serving.py): torch-free, one model (FPN-ResNet34), hash-verified ONNX artifacts.
Requires the artifacts built by scripts/export_serving_artifacts.py (or a pinned Hugging Face revision).
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
from src.utils import artifacts  # noqa: E402
from src.utils.input_validator import validate_satellite_input  # noqa: E402

try:
    for _n in artifacts.manifest()["artifacts"]:
        artifacts.resolve(_n)
    HAVE_ARTIFACTS = True
except artifacts.ArtifactError:
    HAVE_ARTIFACTS = False
needs_artifacts = pytest.mark.skipif(not HAVE_ARTIFACTS, reason="serving artifacts not built / not pinned")


def test_app_and_serving_do_not_import_torch():
    code = "import sys, app, src.serving; print(json.dumps(sorted(m for m in sys.modules if m.split('.')[0] in ('torch','transformers','segmentation_models_pytorch'))))"
    out = subprocess.run([sys.executable, "-c", "import json;" + code], cwd=ROOT, capture_output=True, text=True,
                         env={"PYTHONPATH": str(ROOT), "PATH": "/usr/bin:/bin"})
    assert out.returncode == 0, out.stderr[-2000:]
    assert json.loads(out.stdout.strip().splitlines()[-1]) == []


def test_exactly_one_served_model_with_benchmark_metrics():
    from src.serving import served_models
    models = served_models()
    assert list(models) == ["fpn"]
    assert models["fpn"]["test_metrics_tau_0_5"]["micro_iou"] == 0.4624 and models["fpn"]["threshold"] == 0.5


def test_tampered_artifact_is_never_used(tmp_path, monkeypatch):
    good = artifacts.LOCAL_DIR / "fpn.onnx"
    if not good.exists():
        pytest.skip("fpn.onnx not built locally")
    bad_dir = tmp_path / "art"; bad_dir.mkdir()
    shutil.copy(good, bad_dir / "fpn.onnx")
    with open(bad_dir / "fpn.onnx", "r+b") as f:
        f.seek(1000); f.write(b"\x00\x01\x02\x03")
    monkeypatch.setattr(artifacts, "LOCAL_DIR", bad_dir)
    monkeypatch.setenv("GEOVISION_ARTIFACT_DIR", str(bad_dir))
    monkeypatch.setattr(artifacts, "_resolved", {})
    m = artifacts.manifest(); m["hub"]["revision"] = None
    monkeypatch.setattr(artifacts, "manifest", lambda: m)
    with pytest.raises(artifacts.ArtifactError):
        artifacts.resolve("fpn")


@needs_artifacts
def test_serving_rejects_unvalidated_input():
    import io
    from sklearn.datasets import load_sample_image
    from src.serving import segment_probabilities, InputNotValidatedError
    b = io.BytesIO(); Image.fromarray(load_sample_image("flower.jpg")).save(b, "JPEG")
    val = validate_satellite_input(raw_bytes=b.getvalue(), filename="flower.jpg")
    with pytest.raises(InputNotValidatedError):
        segment_probabilities(val, "fpn")
    with pytest.raises(ValueError):
        segment_probabilities(validate_satellite_input(raw_bytes=(ROOT / "assets/demo/patch_0047.png").read_bytes()), "segformer")


@needs_artifacts
@pytest.mark.parametrize("model", ["fpn"])
def test_serving_matches_pytorch_reference(model):
    torch = pytest.importorskip("torch")
    from src.serving import segment_probabilities as serve
    from src.inference import segment_probabilities as reference
    tiles = sorted((ROOT / "dataset/test/images").glob("*.png"))[:6]
    if not tiles:
        tiles = [ROOT / "assets/demo/patch_0047.png"]
    for tile in tiles:
        v = validate_satellite_input(raw_bytes=tile.read_bytes(), filename=tile.name)
        a, _ = serve(v, model); b, _ = reference(v, model, engine="pytorch")
        assert np.abs(a - b).max() < 1e-3


@needs_artifacts
@pytest.mark.parametrize("model,expected", [
    ("fpn", (256886, 81954, 216760, 2983344)),
])
def test_serving_reproduces_benchmark_confusion_counts(model, expected):
    """Bytes -> gate -> ONNX -> tau=0.5 -> full-res mask must reproduce reports/benchmark-results.csv exactly."""
    from src.serving import segment_probabilities, threshold_to_masks
    tiles = sorted((ROOT / "dataset/test/images").glob("*.png"))
    if not tiles:
        pytest.skip("dataset/test split not present")
    tp = fp = fn = tn = 0
    for p in tiles:
        v = validate_satellite_input(raw_bytes=p.read_bytes(), filename=p.name)
        _, pred = threshold_to_masks(segment_probabilities(v, model)[0], 0.5, v.original_size)
        gt = np.array(Image.open(ROOT / "dataset/test/masks" / p.name).convert("L")) >= 128
        pred = pred.astype(bool)
        tp += int((pred & gt).sum()); fp += int((pred & ~gt).sum()); fn += int((~pred & gt).sum()); tn += int((~pred & ~gt).sum())
    assert (tp, fp, fn, tn) == expected


@needs_artifacts
def test_ui_reference_mask_evaluation():
    """Evaluation tab: the bundled sample's own mask yields metrics equal to an independent computation."""
    from streamlit.testing.v1 import AppTest
    from src.serving import segment_probabilities, threshold_to_masks
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=300); at.run()
    assert not at.exception and not at.selectbox                  # single model, no switcher
    at.button[0].click().run()
    assert not at.exception
    shown = {m.label: m.value for m in at.metric}
    v = validate_satellite_input(raw_bytes=(ROOT / "assets/demo/patch_0047.png").read_bytes(), filename="patch_0047.png")
    _, pred = threshold_to_masks(segment_probabilities(v, "fpn")[0], 0.5, v.original_size)
    gt = np.asarray(Image.open(ROOT / "assets/demo/patch_0047_mask.png").convert("L")) >= 128
    pred = pred.astype(bool); tp = (pred & gt).sum(); fp = (pred & ~gt).sum(); fn = (~pred & gt).sum()
    assert shown["Water IoU"] == f"{tp / (tp + fp + fn):.4f}"
    assert shown["Dice / F1"] == f"{2 * tp / (2 * tp + fp + fn):.4f}"

def test_manifest_declares_one_model_and_two_artifacts():
    m = artifacts.manifest()
    assert list(m["models"]) == ["fpn"]
    assert sorted(m["artifacts"]) == ["domain_screener", "fpn"]
    assert m["artifacts"]["domain_screener"]["file"] == "domain_screener.int8.onnx"
    assert m["total_artifact_bytes"] == sum(v["bytes"] for v in m["artifacts"].values())
    for name in ("unet_plusplus", "deeplabv3_plus", "segformer"):
        assert name not in m["models"] and name not in m["artifacts"]


@needs_artifacts
def test_models_load_lazily_in_the_app(monkeypatch):
    """Opening the app loads no model; Run loads the single production model."""
    import src.serving as srv
    from streamlit.testing.v1 import AppTest
    calls = []
    real = srv.get_session

    def spy(name):
        calls.append(name)
        return real(name)
    monkeypatch.setattr(srv, "get_session", spy)
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=300); at.run()
    assert not at.exception and calls == []                    # page open: nothing loaded
    at.button[0].click().run()
    assert not at.exception and set(calls) == {"fpn"}


@needs_artifacts
def test_screener_self_check_failure_falls_back_to_confirmation(monkeypatch):
    from src.utils import domain_screener as ds
    from src.utils.input_validator import ValidationState
    probe = dict(ds._Probe.get()); probe["self_check"] = {"bundled_sample": 0.01}   # impossible expectation
    monkeypatch.setattr(ds._Probe, "_data", probe)
    ds._Session.reset()
    try:
        tiles = sorted((ROOT / "dataset/test/images").glob("*.png"))
        if len(tiles) < 2:
            pytest.skip("dataset/test split not present")
        tile = tiles[1]
        r = validate_satellite_input(raw_bytes=tile.read_bytes(), filename=tile.name)
        assert r.state == ValidationState.STATE_C_AMBIGUOUS_INPUT and not r.is_valid_for_segmentation
        assert "self-check failed" in r.rejection_reason
    finally:
        ds._Session.reset()
