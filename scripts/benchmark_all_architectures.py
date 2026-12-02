#!/usr/bin/env python3
"""
Identical-protocol comparison of the four registered architectures (development environment, PyTorch).

Same tiles, same gate (validate_satellite_input), same preprocessing (ValidationResult.model_input),
same threshold (0.5), same metric code. Checkpoints are the registry's hash-verified production
checkpoints. Reports test and validation metrics, CPU latency (single thread pool, batch 1),
parameter count and checkpoint size.

Usage: python scripts/benchmark_all_architectures.py [--out reports/input_validation/four_architecture_comparison.json]
"""
import argparse, json, statistics, sys, time
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch  # noqa: E402
from src.utils.input_validator import validate_satellite_input  # noqa: E402
from src.utils.model_registry import load_verified_model, resolve_checkpoint_path, compute_file_sha256  # noqa: E402


def score(model, split):
    tp = fp = fn = tn = 0; lat = []; dices = []; ious = []
    for p in sorted((ROOT / "dataset" / split / "images").glob("*.png")):
        v = validate_satellite_input(raw_bytes=p.read_bytes(), filename=p.name)
        assert v.is_valid_for_segmentation
        x = torch.from_numpy(v.model_input)
        t0 = time.perf_counter()
        with torch.inference_mode():
            prob = torch.sigmoid(model(x)).numpy()[0, 0]
        lat.append((time.perf_counter() - t0) * 1000)
        pred = prob >= 0.5
        gt = np.array(Image.open(ROOT / "dataset" / split / "masks" / p.name).convert("L")) >= 128
        a, b, c = int((pred & gt).sum()), int((pred & ~gt).sum()), int((~pred & gt).sum())
        tp += a; fp += b; fn += c; tn += pred.size - a - b - c
        if a + b + c:
            dices.append(2 * a / (2 * a + b + c)); ious.append(a / (a + b + c))
    return {"TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "micro_iou": tp / (tp + fp + fn), "micro_dice": 2 * tp / (2 * tp + fp + fn),
            "precision": tp / (tp + fp), "recall": tp / (tp + fn), "pixel_accuracy": (tp + tn) / (tp + fp + fn + tn),
            "macro_dice": float(np.mean(dices)), "macro_iou": float(np.mean(ious)),
            "median_latency_ms_torch_cpu": statistics.median(lat)}


ap = argparse.ArgumentParser()
ap.add_argument("--out", type=Path, default=ROOT / "reports/input_validation/four_architecture_comparison.json")
a = ap.parse_args()
torch.set_num_threads(2)
out = {"protocol": "gate -> model_input (RGB/255, bilinear 256) -> sigmoid >= 0.5; micro = pooled pixels; macro = per-tile mean over tiles with TP+FP+FN>0",
       "threads": 2, "models": {}}
for name in ["fpn", "unet_plusplus", "deeplabv3_plus", "segformer"]:
    model = load_verified_model(name, device="cpu").eval()
    ckpt = resolve_checkpoint_path(name, allow_download=False)
    out["models"][name] = {"checkpoint": ckpt.name, "sha256": compute_file_sha256(ckpt), "checkpoint_mb": round(ckpt.stat().st_size / 1e6, 1),
                           "params": sum(p.numel() for p in model.parameters()),
                           "test": score(model, "test"), "val": score(model, "val")}
    t = out["models"][name]["test"]
    print(f"{name:15s} test IoU {t['micro_iou']:.4f} Dice {t['micro_dice']:.4f} P {t['precision']:.4f} R {t['recall']:.4f} "
          f"PA {t['pixel_accuracy']:.4f} lat {t['median_latency_ms_torch_cpu']:.1f}ms params {out['models'][name]['params']/1e6:.2f}M")
a.out.write_text(json.dumps(out, indent=1))
