#!/usr/bin/env python3
"""
Parity of the SERVED ONNX graphs (src/serving.py, ONNX Runtime) against the PyTorch reference checkpoints
(src/inference.py), for the two production models, on genuine tiles. Development environment only.

Every tile passes validate_satellite_input(); both engines consume the identical ValidationResult.model_input.
Reports probability max/mean absolute difference, mask agreement at tau = 0.5, tiles with any mask
difference, and median latency per engine.

Usage: python scripts/verify_pytorch_onnx_parity.py [--splits val test] [--out ...json]
"""
import argparse, json, platform, statistics, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.utils.input_validator import validate_satellite_input  # noqa: E402
from src.serving import segment_probabilities as serve, served_models  # noqa: E402
from src.inference import segment_probabilities as reference  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--splits", nargs="+", default=["val", "test"])
ap.add_argument("--out", type=Path, default=ROOT / "reports/input_validation/pytorch_onnx_parity.json")
a = ap.parse_args()
vals = [validate_satellite_input(raw_bytes=p.read_bytes(), filename=p.name)
        for s in a.splits for p in sorted((ROOT / "dataset" / s / "images").glob("*.png"))]
assert all(v.is_valid_for_segmentation for v in vals), "a genuine tile was rejected by the gate"
import torch, onnxruntime
torch.set_num_threads(2)
report = {"n_tiles": len(vals), "splits": a.splits, "threshold": 0.5, "platform": platform.platform(),
          "torch": torch.__version__, "onnxruntime": onnxruntime.__version__, "models": {}}
for model in served_models():
    maxd = sumd = 0.0; n = agree = mism = 0; lat = {"pytorch_reference": [], "onnxruntime_served": []}
    for v in vals:
        pt, lp = reference(v, model); ox, lo = serve(v, model)
        d = np.abs(pt.astype(np.float64) - ox.astype(np.float64))
        maxd = max(maxd, float(d.max())); sumd += float(d.sum()); n += d.size
        eq = int(((pt >= 0.5) == (ox >= 0.5)).sum()); agree += eq; mism += int(eq != d.size)
        lat["pytorch_reference"].append(lp); lat["onnxruntime_served"].append(lo)
    report["models"][model] = {"prob_max_abs_diff": maxd, "prob_mean_abs_diff": sumd / n, "mask_agreement_at_0_5": agree / n,
                               "tiles_with_any_mask_disagreement": mism,
                               "median_latency_ms": {k: round(statistics.median(v), 2) for k, v in lat.items()}}
    print(model, json.dumps(report["models"][model]))
a.out.parent.mkdir(parents=True, exist_ok=True); a.out.write_text(json.dumps(report, indent=1))
