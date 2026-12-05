#!/usr/bin/env python3
"""
Build the self-contained ONNX artifacts served by the torch-free production runtime (src/serving.py).

  fpn.onnx             <- checkpoints/fpn_best.pth           (hash-verified via the model registry)
  unet_plusplus.onnx   <- checkpoints/unet_plusplus_best.pth (hash-verified via the model registry)
  domain_screener.int8.onnx <- smp-hub/resnet34.imagenet@pinned (hash-verified) -> 1280-d probe features,
                               int8 static QDQ quantisation calibrated on the screening corpus' calib split

The two segmentation graphs stay full fp32 (no numerical change). Each graph is exported with the legacy
TorchScript exporter (opset 17, single file, no external data) and checked against PyTorch on genuine tiles.
After this script, refit the probe on the int8 features: python scripts/calibrate_domain_screener.py <corpus> --write-probe
These artifacts are derived from, and do not change, the original checkpoints.

Usage: python scripts/export_serving_artifacts.py --screener-corpus <corpus_dir> [--out build/serving_artifacts]
"""
import argparse, hashlib, json, sys, warnings
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.inference import load_model  # noqa: E402
from src.utils import domain_screener as ds  # noqa: E402
from src.utils.model_registry import resolve_checkpoint_path, compute_file_sha256  # noqa: E402
from src.utils.input_validator import validate_satellite_input  # noqa: E402


def load_reference_encoder():
    """Pinned, hash-verified ImageNet ResNet34 encoder (development only; production never loads PyTorch)."""
    import segmentation_models_pytorch as smp
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    path = hf_hub_download(ds.ENCODER_REPO, ds.ENCODER_FILENAME, revision=ds.ENCODER_REVISION)
    if sha(path) != ds.ENCODER_SHA256:
        raise SystemExit("screener encoder SHA-256 mismatch")
    with torch.device("meta"):
        enc = smp.encoders.get_encoder("resnet34", in_channels=3, depth=5, weights=None)
    enc.load_state_dict({k: v for k, v in load_file(path).items() if not k.startswith("fc.")}, strict=True, assign=True)
    return enc.eval()


class ScreenerFeatures(torch.nn.Module):
    """Same computation as domain_screener.extract_features, as one graph: (N,3,224,224) -> (N,1280)."""
    def __init__(self, enc):
        super().__init__()
        self.enc = enc

    def forward(self, x):
        f = self.enc(x)
        c5, c4 = f[-1], f[-2]
        feats = torch.cat([c5.mean((2, 3)), c5.std((2, 3)), c4.mean((2, 3))], 1)
        return torch.nn.functional.normalize(feats, dim=-1)


def export(module, dummy, path, in_name, out_name):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(module, dummy, str(path), input_names=[in_name], output_names=[out_name], opset_version=17,
                          dynamic_axes={in_name: {0: "batch"}, out_name: {0: "batch"}}, dynamo=False)
    import onnx
    onnx.checker.check_model(str(path))


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", type=Path, default=ROOT / "build/serving_artifacts")
    ap.add_argument("--screener-corpus", type=Path, required=True, help="corpus with manifest.csv; calib split used for quantisation")
    a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    import onnxruntime as ort
    tiles = sorted((ROOT / "dataset/test/images").glob("*.png")) + sorted((ROOT / "dataset/val/images").glob("*.png"))
    vals = [validate_satellite_input(raw_bytes=p.read_bytes(), filename=p.name) for p in tiles]
    manifest = {"artifacts": {}, "opset": 17, "torch": torch.__version__, "parity_tiles": len(vals)}

    for name in ["fpn", "unet_plusplus"]:
        model = load_model(name).eval()
        path = a.out / f"{name}.onnx"
        export(model, torch.zeros(1, 3, 256, 256), path, "input", "logits")
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        maxd, agree, n = 0.0, 0, 0
        with torch.inference_mode():
            for v in vals:
                pt = torch.sigmoid(model(torch.from_numpy(v.model_input))).numpy()
                ox = 1 / (1 + np.exp(-sess.run(None, {"input": v.model_input})[0].astype(np.float64)))
                maxd = max(maxd, float(np.abs(pt - ox).max())); agree += int(((pt >= .5) == (ox >= .5)).sum()); n += pt.size
        ckpt = resolve_checkpoint_path(name, allow_download=False)
        manifest["artifacts"][name] = {"file": path.name, "sha256": sha(path), "bytes": path.stat().st_size,
                                       "source_checkpoint": ckpt.name, "source_checkpoint_sha256": compute_file_sha256(ckpt),
                                       "input": "float32 (N,3,256,256), RGB/255", "output": "logits (N,1,256,256)",
                                       "parity_vs_pytorch": {"prob_max_abs_diff": maxd, "mask_agreement_at_0_5": agree / n}}
        print(name, manifest["artifacts"][name]["parity_vs_pytorch"])

    enc = load_reference_encoder()
    feat_mod = ScreenerFeatures(enc).eval()
    fp32 = a.out / "_screener_fp32.onnx"
    export(feat_mod, torch.zeros(1, 3, 224, 224), fp32, "image", "features")
    import csv
    from onnxruntime.quantization import quantize_static, QuantFormat, QuantType, CalibrationDataReader
    from onnxruntime.quantization.shape_inference import quant_pre_process
    from src.utils.image_decoding import decode_upload, DecodeError
    calib = []
    for r in csv.DictReader(open(a.screener_corpus / "manifest.csv")):
        if r["split"] == "calib":
            try:
                calib.append(ds.preprocess(decode_upload((a.screener_corpus / "images" / r["file"]).read_bytes()).rgb)[None])
            except DecodeError:
                pass

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.it = iter([{"image": x} for x in calib])

        def get_next(self):
            return next(self.it, None)
    pre = a.out / "_screener_pre.onnx"; path = a.out / "domain_screener.int8.onnx"
    quant_pre_process(str(fp32), str(pre))
    quantize_static(str(pre), str(path), Reader(), quant_format=QuantFormat.QDQ, per_channel=True,
                    weight_type=QuantType.QInt8, activation_type=QuantType.QUInt8)
    sess32 = ort.InferenceSession(str(fp32), providers=["CPUExecutionProvider"])
    sess8 = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    maxf = 0.0
    for v in vals:
        x = ds.preprocess(np.asarray(v.clean_image))[None]
        maxf = max(maxf, float(np.abs(sess32.run(None, {"image": x})[0] - sess8.run(None, {"image": x})[0]).max()))
    fp32.unlink(); pre.unlink()
    manifest["artifacts"]["domain_screener"] = {
        "file": path.name, "sha256": sha(path), "bytes": path.stat().st_size,
        "source": f"{ds.ENCODER_REPO}@{ds.ENCODER_REVISION} ({ds.ENCODER_FILENAME} sha256 {ds.ENCODER_SHA256})",
        "input": "float32 (N,3,224,224) ImageNet-normalised", "output": "L2-normalised features (N,1280)",
        "quantization": f"int8 static QDQ, per-channel weights, {len(calib)} calibration images (screening corpus calib split)",
        "parity_vs_pytorch": {"feature_max_abs_diff_int8_vs_fp32": maxf,
                              "note": "probe is refitted on the int8 features (scripts/calibrate_domain_screener.py)"}}
    print("domain_screener int8", path.stat().st_size, "feature max abs diff vs fp32", maxf)
    (a.out / "serving_manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps({k: (v["sha256"], v["bytes"]) for k, v in manifest["artifacts"].items()}, indent=1))


if __name__ == "__main__":
    main()
