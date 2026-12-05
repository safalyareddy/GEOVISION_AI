#!/usr/bin/env python3
"""
Diagnose the "0.00 % predicted water" report: run the production inference path end-to-end on real dataset tiles and
controlled variants of them, check every step, and compare with the PyTorch reference and with the preprocessing of
the currently deployed app (main branch: PIL -> RGB -> torchvision Resize(256) -> ToTensor).

Inputs (all genuine dataset pixels; nothing synthetic except the documented transformations):
  pos_png      dataset/val tile with the most labelled water (deterministic choice)
  pos_jpg      the same tile re-encoded as JPEG (quality 90)
  pos_stretch  the same tile contrast-stretched (1st-99th percentile -> 0-255), like ordinary display imagery
  pos_geotiff  the same tile as a 16-bit GeoTIFF (DN = value/255*10000) with UTM 33N, 10 m georeferencing tags
  empty_png    a dataset/val tile whose mask has no water
  demo_r2      the bundled demo tile assets/demo/patch_0047.png (scene R2)

Note: dataset/val tiles are 50 %-overlapping windows of the same scene as the production model's training tiles,
so their scores are optimistic; they verify the pipeline, not generalisation.

  python scripts/diagnose_production_inference.py  -> reports/production_inference_diagnosis.json
"""
import io, json, sys, time
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.utils.input_validator import validate_satellite_input  # noqa: E402
from src.serving import get_session, served_models  # noqa: E402
from src.utils.artifacts import manifest, resolve, sha256_file  # noqa: E402


def stats_metrics(pred, gt):
    tp = int((pred & gt).sum()); fp = int((pred & ~gt).sum()); fn = int((~pred & gt).sum())
    d = lambda a, b: round(a / b, 4) if b else None
    return {"pred_water_px": int(pred.sum()), "gt_water_px": int(gt.sum()), "tp": tp, "fp": fp, "fn": fn,
            "iou": d(tp, tp + fp + fn), "dice": d(2 * tp, 2 * tp + fp + fn), "precision": d(tp, tp + fp), "recall": d(tp, tp + fn)}


def geotiff_bytes(rgb):
    import tifffile
    dn = np.rint(rgb.astype(np.float32) / 255.0 * 10000).astype(np.uint16)
    keys = (1, 1, 0, 3, 1024, 0, 1, 1, 1025, 0, 1, 1, 3072, 0, 1, 32633)
    b = io.BytesIO()
    tifffile.imwrite(b, dn, photometric="rgb", extratags=[(34735, "H", len(keys), keys, True), (33550, "d", 3, (10.0, 10.0, 0.0), True),
                                                          (33922, "d", 6, (0, 0, 0, 500000.0, 3100000.0, 0), True)])
    return b.getvalue()


def main_branch_preprocess(raw):
    import torchvision.transforms as T
    img = Image.open(io.BytesIO(raw))
    return T.Compose([T.Resize((256, 256)), T.ToTensor()])(img.convert("RGB")).unsqueeze(0).numpy(), img.mode


def main():
    import torch
    from src.inference import load_model
    rep = {"artifact": {}, "inputs": {}}
    m = manifest(); spec = m["artifacts"]["fpn"]; path = resolve("fpn")
    rep["artifact"] = {"file": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path), "sha256_expected": spec["sha256"],
                       "sha256_actual": sha256_file(path), "provenance": spec["provenance"], "threshold": served_models()["fpn"]["threshold"]}
    sess = get_session("fpn")
    rep["artifact"]["onnx_input"] = [(i.name, i.shape, i.type) for i in sess.get_inputs()]
    rep["artifact"]["onnx_output"] = [(o.name, o.shape, o.type) for o in sess.get_outputs()]
    ckpt = ROOT / "checkpoints/fpn_best.pth"
    rep["artifact"]["pytorch_checkpoint_sha256"] = sha256_file(ckpt)
    pt = load_model("fpn", device="cpu")
    thr = served_models()["fpn"]["threshold"]

    val = sorted((ROOT / "dataset/val/masks").glob("*.png"))
    water = [(int((np.asarray(Image.open(p).convert("L")) >= 128).sum()), p.stem) for p in val]
    pos = max(water)[1]; empty = next(s for n, s in sorted(water) if n == 0)
    rgb = np.asarray(Image.open(ROOT / f"dataset/val/images/{pos}.png").convert("RGB"))
    gt_pos = np.asarray(Image.open(ROOT / f"dataset/val/masks/{pos}.png").convert("L")) >= 128
    lo, hi = np.percentile(rgb, (1, 99)); stretched = np.clip((rgb.astype(np.float32) - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)
    enc = lambda a, fmt, **k: (lambda b: (Image.fromarray(a).save(b, fmt, **k), b.getvalue())[1])(io.BytesIO())
    cases = {
        "pos_png": (enc(rgb, "PNG"), f"{pos}.png", gt_pos),
        "pos_jpg": (enc(rgb, "JPEG", quality=90), f"{pos}.jpg", gt_pos),
        "pos_stretch": (enc(stretched, "PNG"), f"{pos}_stretched.png", gt_pos),
        "pos_geotiff": (geotiff_bytes(rgb), f"{pos}.tif", gt_pos),
        "empty_png": ((ROOT / f"dataset/val/images/{empty}.png").read_bytes(), f"{empty}.png",
                      np.asarray(Image.open(ROOT / f"dataset/val/masks/{empty}.png").convert("L")) >= 128),
        "demo_r2": ((ROOT / "assets/demo/patch_0047.png").read_bytes(), "patch_0047.png",
                    np.asarray(Image.open(ROOT / "assets/demo/patch_0047_mask.png").convert("L")) >= 128),
    }
    for name, (raw, fn, gt) in cases.items():
        r = {"filename": fn, "bytes": len(raw)}
        v = validate_satellite_input(raw_bytes=raw, filename=fn)
        r.update(state=v.state.value, valid_for_segmentation=v.is_valid_for_segmentation, original_size=v.original_size,
                 geospatially_verified=v.is_geospatially_verified, crs=v.crs_info,
                 pixel_scale_m=list(v.pixel_scale_m) if v.pixel_scale_m else None, advisories=v.advisories)
        if v.model_input is not None:
            x = v.model_input
            r["model_input"] = {"shape": list(x.shape), "dtype": str(x.dtype), "min": float(x.min()), "max": float(x.max()), "mean": float(x.mean())}
            ref = np.asarray(v.clean_image.convert("RGB").resize((256, 256), Image.BILINEAR), np.float32).transpose(2, 0, 1)[None] / 255
            r["model_input"]["matches_RGB_div255_bilinear_NCHW"] = float(np.abs(x - ref).max())
            t0 = time.perf_counter(); logits = sess.run(None, {sess.get_inputs()[0].name: x})[0]; lat = (time.perf_counter() - t0) * 1000
            p_onnx = 1 / (1 + np.exp(-logits.astype(np.float64)))
            with torch.inference_mode():
                p_pt = torch.sigmoid(pt(torch.from_numpy(x))).numpy()
            r["logits"] = {"shape": list(logits.shape), "min": float(logits.min()), "max": float(logits.max())}
            r["prob"] = {"min": float(p_onnx.min()), "max": float(p_onnx.max()), "mean": float(p_onnx.mean())}
            r["onnx_vs_pytorch_max_abs_prob_diff"] = float(np.abs(p_onnx - p_pt).max())
            r["onnx_vs_pytorch_mask_agreement"] = float(((p_onnx >= thr) == (p_pt >= thr)).mean())
            m256 = (p_onnx[0, 0] >= thr).astype(np.uint8)
            full = np.asarray(Image.fromarray(m256 * 255).resize(v.original_size, Image.NEAREST)) > 127
            r["threshold"] = thr; r["latency_ms_single_run"] = round(lat, 1)
            r["coverage_pct_full_res"] = round(float(full.mean() * 100), 3)
            r["metrics_vs_dataset_mask"] = stats_metrics(full, gt) if gt.shape == full.shape else "mask size differs"
        try:
            xm, mode = main_branch_preprocess(raw)
            with torch.inference_mode():
                pm = torch.sigmoid(pt(torch.from_numpy(xm))).numpy()
            r["deployed_main_preprocessing"] = {"pil_mode": mode, "input_min": float(xm.min()), "input_max": float(xm.max()),
                                                "prob_max": float(pm.max()), "coverage_pct_256": round(float((pm >= 0.5).mean() * 100), 3)}
        except Exception as e:
            r["deployed_main_preprocessing"] = {"error": f"{type(e).__name__}: {e}"}
        rep["inputs"][name] = r
        print(name, r.get("state"), "cov", r.get("coverage_pct_full_res"), "main-path cov", r["deployed_main_preprocessing"].get("coverage_pct_256"),
              "metrics", r.get("metrics_vs_dataset_mask"), flush=True)
    rep["note"] = ("dataset/val tiles overlap the production model's training tiles (50 % windows of one scene): pipeline check, "
                   "not a generalisation estimate. Latency measured while research training was running on the same machine.")
    out = ROOT / "reports/production_inference_diagnosis.json"; out.write_text(json.dumps(rep, indent=1, default=str))
    print("wrote", out)


if __name__ == "__main__":
    main()
