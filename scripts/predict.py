#!/usr/bin/env python3
"""
Command-line inference with the single production model (FPN-ResNet34 ONNX, threshold 0.5), using exactly the app's
path: input validation gate -> ONNX Runtime -> mask at the original resolution.

  python scripts/predict.py IMAGE [IMAGE ...] [--out-dir predictions/] [--threshold 0.5]

Writes <stem>_mask.png (255 = water) per input and prints coverage, area and latency. Inputs rejected by the
satellite-input gate (photos, documents, logos) are reported and skipped.
"""
import argparse, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+"); ap.add_argument("--out-dir", default="predictions"); ap.add_argument("--threshold", type=float, default=0.5)
    a = ap.parse_args()
    from src.utils.input_validator import validate_satellite_input
    from src.serving import predict
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True); rc = 0
    for f in map(Path, a.images):
        v = validate_satellite_input(raw_bytes=f.read_bytes(), filename=f.name)
        if not getattr(v, "is_valid", True) or getattr(v, "model_input", None) is None:
            print(json.dumps({"file": str(f), "rejected": True, "state": str(getattr(v, "state", "")), "reason": getattr(v, "message", "")})); rc = 1; continue
        r = predict(v, "fpn", a.threshold)
        dst = out / f"{f.stem}_mask.png"; r["mask_image"].save(dst)
        print(json.dumps({"file": str(f), "mask": str(dst), "threshold": r["threshold"], "water_coverage_pct": r["water_coverage_pct"],
                          "water_area_km2": r["water_area_km2"], "area_note": r["area_note"], "latency_ms": r["latency_ms"]}))
    sys.exit(rc)


if __name__ == "__main__":
    main()
