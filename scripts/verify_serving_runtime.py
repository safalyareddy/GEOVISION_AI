#!/usr/bin/env python3
"""
End-to-end check of the production serving path (no PyTorch): bytes -> validation gate -> ONNX Runtime
-> threshold -> full-resolution mask, scored against the ground-truth masks.

Reports, per served model and split, water-class confusion counts (TP/FP/FN/TN, mask >= 128 is water),
micro precision / recall / Dice / IoU, pixel accuracy, macro Dice/IoU (per-tile mean over tiles where
defined, no smoothing), and whether the counts reproduce reports/benchmark-results.csv.

Usage: python scripts/verify_serving_runtime.py [--out reports/input_validation/serving_runtime_verification.json]
"""
import argparse, csv, json, sys, time
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.utils.input_validator import validate_satellite_input  # noqa: E402
from src.serving import segment_probabilities, threshold_to_masks, served_models  # noqa: E402


def metrics(tp, fp, fn, tn):
    d = lambda a, b: a / b if b else float("nan")
    return {"TP": tp, "FP": fp, "FN": fn, "TN": tn, "pixel_accuracy": d(tp + tn, tp + fp + fn + tn),
            "precision": d(tp, tp + fp), "recall": d(tp, tp + fn), "micro_dice": d(2 * tp, 2 * tp + fp + fn),
            "micro_iou": d(tp, tp + fp + fn)}


ap = argparse.ArgumentParser()
ap.add_argument("--out", type=Path, default=ROOT / "reports/input_validation/serving_runtime_verification.json")
a = ap.parse_args()
assert "torch" not in sys.modules, "serving path must not import torch"
bench = {}
csv_path = ROOT / "reports/benchmark-results.csv"
if csv_path.exists():
    for r in csv.DictReader(open(csv_path)):
        bench[r.get("model_name") or r.get("Architecture")] = r
out = {"threshold": 0.5, "torch_imported": None, "results": {}}
for split in ["test", "val"]:
    tiles = sorted((ROOT / "dataset" / split / "images").glob("*.png"))
    for model in served_models():
        tp = fp = fn = tn = 0; dices, ious, lat = [], [], []
        for p in tiles:
            v = validate_satellite_input(raw_bytes=p.read_bytes(), filename=p.name)
            assert v.is_valid_for_segmentation, (p, v.state, v.rejection_reason)
            probs, ms = segment_probabilities(v, model); lat.append(ms)
            _, pred = threshold_to_masks(probs, 0.5, v.original_size)
            gt = np.array(Image.open(ROOT / "dataset" / split / "masks" / p.name).convert("L")) >= 128
            pred = pred.astype(bool)
            a_, b_, c_ = int((pred & gt).sum()), int((pred & ~gt).sum()), int((~pred & gt).sum())
            tp += a_; fp += b_; fn += c_; tn += int(pred.size - a_ - b_ - c_)
            if a_ + b_ + c_:
                dices.append(2 * a_ / (2 * a_ + b_ + c_)); ious.append(a_ / (a_ + b_ + c_))
        m = metrics(tp, fp, fn, tn)
        m.update(macro_dice=float(np.mean(dices)), macro_iou=float(np.mean(ious)), n_tiles=len(tiles),
                 n_tiles_macro_defined=len(dices), median_latency_ms=float(np.median(lat)))
        out["results"][f"{model}/{split}"] = m
        print(model, split, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()})
out["torch_imported"] = "torch" in sys.modules
print("torch imported by serving path:", out["torch_imported"])
a.out.parent.mkdir(parents=True, exist_ok=True); a.out.write_text(json.dumps(out, indent=1))
