#!/usr/bin/env python3
"""
Error analysis from saved probabilities (validation out-of-fold by default; test only for final reporting).

  python research/error_analysis.py --run research/experiments/<exp_id>/fold3 [--which val|test] [--threshold 0.5]

Writes <run>/error_analysis_<which>/: per-tile panels (image | GT | prediction | TP/FP/FN overlay), the 8 worst
tiles by FN+FP, component-size detection rates, thin-structure recall, brightness of FN/FP pixels relative to
the image's land pixels, and the effect of simple morphological post-processing (tested, not assumed).
"""
import argparse, json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]


def load(tile):
    sp, st = tile.split("/")
    img = np.asarray(Image.open(ROOT / "dataset" / sp / "images" / f"{st}.png").convert("RGB"))
    gt = np.asarray(Image.open(ROOT / "dataset" / sp / "masks" / f"{st}.png").convert("L")) >= 128
    return img, gt


def stretch(img):
    v = img[img.max(-1) > 0]
    lo, hi = (np.percentile(v, [1, 99]) if v.size else (0, 255))
    return np.clip((img.astype(np.float32) - lo) / max(hi - lo, 1) * 255, 0, 255).astype(np.uint8)


def panel(img, gt, pr, title):
    s = stretch(img); ov = s.copy()
    ov[pr & gt] = [0, 200, 255]; ov[pr & ~gt] = [255, 50, 50]; ov[~pr & gt] = [255, 210, 0]
    g = np.repeat((gt * 255).astype(np.uint8)[..., None], 3, -1); p = np.repeat((pr * 255).astype(np.uint8)[..., None], 3, -1)
    im = Image.fromarray(np.concatenate([s, g, p, ov], 1)); ImageDraw.Draw(im).text((4, 4), title, fill=(255, 255, 0))
    return im


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--which", default="val", choices=["val", "test"]); ap.add_argument("--threshold", type=float, default=0.5)
    a = ap.parse_args()
    z = np.load(a.run / f"{a.which}_probs.npz"); probs = z["probs"].astype(np.float32) / 255; tiles = [str(t) for t in z["tiles"]]
    out = a.run / f"error_analysis_{a.which}"; out.mkdir(exist_ok=True)
    t = a.threshold; per = []; comp = {"<50": [0, 0], "50-499": [0, 0], "500-4999": [0, 0], ">=5000": [0, 0]}
    thin_tp = thin_n = thick_tp = thick_n = 0; fn_rel = []; fp_rel = []; tp_rel = []
    post = {"none": [0, 0, 0], "open3": [0, 0, 0], "close3": [0, 0, 0], "remove_lt20px": [0, 0, 0]}
    for prob, tile in zip(probs, tiles):
        img, gt = load(tile); pr = prob >= t
        tp, fp, fn = int((pr & gt).sum()), int((pr & ~gt).sum()), int((~pr & gt).sum())
        per.append({"tile": tile, "tp": tp, "fp": fp, "fn": fn, "gt_px": int(gt.sum()), "iou": tp / (tp + fp + fn) if tp + fp + fn else None})
        lab, n = ndimage.label(gt, np.ones((3, 3)))
        if n:
            sizes = np.bincount(lab.ravel()); hit = np.bincount(lab.ravel(), weights=pr.ravel().astype(float))
            for c in range(1, n + 1):
                b = "<50" if sizes[c] < 50 else "50-499" if sizes[c] < 500 else "500-4999" if sizes[c] < 5000 else ">=5000"
                comp[b][1] += 1; comp[b][0] += int(hit[c] / sizes[c] >= 0.5)
        core = ndimage.binary_erosion(gt, np.ones((3, 3))); thin = gt & ~core       # within 1 px of the edge / 1-2 px wide
        thin_tp += int((pr & thin).sum()); thin_n += int(thin.sum()); thick_tp += int((pr & core).sum()); thick_n += int(core.sum())
        lum = img.astype(np.float32).mean(-1); land = lum[~gt & (img.max(-1) > 0)]
        if land.size > 100:
            med = np.median(land)
            if fn: fn_rel.append(float(np.median(lum[~pr & gt]) / max(med, 1)))
            if fp: fp_rel.append(float(np.median(lum[pr & ~gt]) / max(med, 1)))
            if tp: tp_rel.append(float(np.median(lum[pr & gt]) / max(med, 1)))
        for name, m in {"none": pr, "open3": ndimage.binary_opening(pr, np.ones((3, 3))),
                        "close3": ndimage.binary_closing(pr, np.ones((3, 3))),
                        "remove_lt20px": ndimage.binary_opening(pr, np.ones((1, 1))) if False else
                        (lambda l, k: np.isin(l, np.where(np.bincount(l.ravel()) >= 20)[0]) & (l > 0))(*ndimage.label(pr, np.ones((3, 3))))}.items():
            post[name][0] += int((m & gt).sum()); post[name][1] += int((m & ~gt).sum()); post[name][2] += int((~m & gt).sum())
    worst = sorted(per, key=lambda r: -(r["fn"] + r["fp"]))[:8]
    for r in worst:
        img, gt = load(r["tile"]); pr = probs[tiles.index(r["tile"])] >= t
        panel(img, gt, pr, f"{r['tile']} IoU={r['iou'] if r['iou'] is None else round(r['iou'], 3)} FN={r['fn']} FP={r['fp']}").save(
            out / f"worst_{r['tile'].replace('/', '_')}.png")
    res = {"threshold": t, "n_tiles": len(tiles),
           "component_detection": {k: {"detected": v[0], "total": v[1], "rate": v[0] / v[1] if v[1] else None} for k, v in comp.items()},
           "recall_thin_edge_pixels": thin_tp / thin_n if thin_n else None, "recall_interior_pixels": thick_tp / thick_n if thick_n else None,
           "median_brightness_vs_land": {"false_negatives": float(np.median(fn_rel)) if fn_rel else None,
                                         "false_positives": float(np.median(fp_rel)) if fp_rel else None,
                                         "true_positives": float(np.median(tp_rel)) if tp_rel else None},
           "postprocessing_micro_iou": {k: v[0] / (v[0] + v[1] + v[2]) for k, v in post.items()},
           "worst_tiles": worst}
    (out / "summary.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "worst_tiles"}, indent=1))


if __name__ == "__main__":
    main()
