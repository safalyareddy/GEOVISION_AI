#!/usr/bin/env python3
"""
Export a research checkpoint to a single-file ONNX graph with the production contract
((N,3,256,256) float32 RGB/255 -> (N,1,256,256) logits) and verify it against PyTorch.

  python research/export_candidate.py research/checkpoints/<exp>_foldall.pth --threshold 0.5

Writes build/candidates/<exp>.onnx and research/reports/onnx_parity_<exp>.json. Production artifacts are untouched.
"""
import argparse, hashlib, json, statistics, sys, time, warnings
from pathlib import Path
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "research"))
import importlib.util
spec = importlib.util.spec_from_file_location("rtrain", ROOT / "research/train.py"); T = importlib.util.module_from_spec(spec); spec.loader.exec_module(T)

ap = argparse.ArgumentParser(); ap.add_argument("checkpoint", type=Path); ap.add_argument("--threshold", type=float, required=True)
a = ap.parse_args()
ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False); cfg = dict(ck["config"]); cfg["encoder_weights"] = None
model = T.Wrapped(T.build(cfg), cfg.get("normalization", "none"), cfg.get("input_scale", 1)); model.load_state_dict(ck["state_dict"]); model.eval()
out = ROOT / "build/candidates" / f"{cfg['exp_id']}.onnx"; out.parent.mkdir(parents=True, exist_ok=True)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    torch.onnx.export(model, torch.zeros(1, 3, 256, 256), str(out), input_names=["input"], output_names=["logits"], opset_version=17,
                      dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}}, dynamo=False)
import onnx, onnxruntime as ort
onnx.checker.check_model(str(out))
so = ort.SessionOptions(); so.intra_op_num_threads = 2; so.enable_mem_pattern = False
sess = ort.InferenceSession(str(out), so, providers=["CPUExecutionProvider"])
torch.set_num_threads(2)
tiles = sorted((ROOT / "dataset/val/images").glob("*.png")) + sorted((ROOT / "dataset/test/images").glob("*.png"))
maxd = 0.0; sd = 0.0; n = agree = mism = 0; lt = []; lo = []
for p in tiles:
    x = (np.asarray(Image.open(p).convert("RGB"), np.float32) / 255).transpose(2, 0, 1)[None].copy()
    t0 = time.perf_counter()
    with torch.inference_mode():
        pt = torch.sigmoid(model(torch.from_numpy(x))).numpy()
    lt.append((time.perf_counter() - t0) * 1000); t0 = time.perf_counter()
    ox = 1 / (1 + np.exp(-sess.run(None, {"input": x})[0].astype(np.float64)))
    lo.append((time.perf_counter() - t0) * 1000)
    d = np.abs(pt - ox); maxd = max(maxd, float(d.max())); sd += float(d.sum()); n += d.size
    eq = int(((pt >= a.threshold) == (ox >= a.threshold)).sum()); agree += eq; mism += int(eq != d.size)
rep = {"exp_id": cfg["exp_id"], "onnx": str(out.relative_to(ROOT)), "onnx_bytes": out.stat().st_size,
       "onnx_sha256": hashlib.sha256(out.read_bytes()).hexdigest(), "source_checkpoint": str(a.checkpoint),
       "source_checkpoint_sha256": hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(), "threshold": a.threshold,
       "n_tiles": len(tiles), "prob_max_abs_diff": maxd, "prob_mean_abs_diff": sd / n, "mask_agreement": agree / n,
       "tiles_with_any_mask_difference": mism, "median_latency_ms": {"pytorch_cpu_2t": statistics.median(lt), "onnxruntime_cpu_2t": statistics.median(lo)},
       "params": sum(p.numel() for p in model.parameters())}
(ROOT / "research/reports").mkdir(parents=True, exist_ok=True)
(ROOT / f"research/reports/onnx_parity_{cfg['exp_id']}.json").write_text(json.dumps(rep, indent=1))
print(json.dumps(rep, indent=1))
