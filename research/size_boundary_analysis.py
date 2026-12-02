#!/usr/bin/env python3
"""
Water-size, thin-structure and boundary breakdown (definitions fixed in advance, identical for every model).

Size categories: 8-connected ground-truth water components by pixel area (bins used since the 2026-10-21 audit):
  tiny < 50 px | small 50-499 | medium 500-4999 | large >= 5000.
  Per category: pixel recall inside those components and component detection rate (>= 50 % of pixels predicted).
  Precision is not defined per GT-size category (false positives have no GT size), so it is reported overall.
Boundary: Boundary IoU (Cheng et al., CVPR 2021) with d = 2 px:
  BIoU = |(G_d ∩ G) ∩ (P_d ∩ P)| / |(G_d ∩ G) ∪ (P_d ∩ P)|, X_d = pixels within d of X's contour.
  Edge recall: recall on GT pixels within 1 px of the GT contour (3x3 dilation minus erosion, inside GT).
  Interior recall: recall on GT pixels eroded by 2 px.  Interior precision: precision of predictions outside the
  2 px GT boundary band.
Brightness: luminance of FN / FP pixels relative to the tile's median land luminance (dim-water misses,
bright-land false positives).

Usage:
  python research/size_boundary_analysis.py --val E00_baseline_fpn_focaltversky E13_arch_unet ...   (folds 3,0)
  python research/size_boundary_analysis.py --test-production                                        (locked FPN, tau 0.5, R2)
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
BINS = [("tiny<50", 0, 50), ("small50-499", 50, 500), ("medium500-4999", 500, 5000), ("large>=5000", 5000, 10**9)]
K3 = np.ones((3, 3), bool)


def contour_band(x, d):
    return x & ~ndimage.binary_erosion(x, K3, iterations=d) if x.any() else x


def analyse(pairs, t):
    acc = {b: [0, 0, 0, 0] for b, _, _ in BINS}          # recall_tp, recall_n, comps_detected, comps_total
    bi = [0, 0]; edge = [0, 0]; inner = [0, 0]; inner_p = [0, 0]; TP = FP = FN = TN = 0; fn_dim = [0, 0]; fp_bright = [0, 0]
    for img, gt, prob in pairs:
        pr = prob >= t
        TP += int((pr & gt).sum()); FP += int((pr & ~gt).sum()); FN += int((~pr & gt).sum()); TN += int((~pr & ~gt).sum())
        lab, n = ndimage.label(gt, K3)
        if n:
            sizes = np.bincount(lab.ravel()); hits = np.bincount(lab.ravel(), weights=pr.ravel().astype(float))
            for c in range(1, n + 1):
                for b, lo, hi in BINS:
                    if lo <= sizes[c] < hi:
                        acc[b][0] += int(hits[c]); acc[b][1] += int(sizes[c]); acc[b][3] += 1; acc[b][2] += int(hits[c] / sizes[c] >= 0.5)
        gb, pb = contour_band(gt, 2), contour_band(pr, 2)
        bi[0] += int((gb & pb).sum()); bi[1] += int((gb | pb).sum())
        e = contour_band(gt, 1); edge[0] += int((pr & e).sum()); edge[1] += int(e.sum())
        core = ndimage.binary_erosion(gt, K3, iterations=2) if gt.any() else gt
        inner[0] += int((pr & core).sum()); inner[1] += int(core.sum())
        outside_band = ~(ndimage.binary_dilation(gt, K3, iterations=2) & ~core)
        inner_p[0] += int((pr & gt & outside_band).sum()); inner_p[1] += int((pr & outside_band).sum())
        lum = img.astype(np.float32).mean(-1); land = lum[~gt & (img.max(-1) > 0)]
        if land.size > 100:
            med = np.median(land)
            fnm = ~pr & gt; fpm = pr & ~gt
            fn_dim[0] += int((lum[fnm] < med * 1.1).sum()); fn_dim[1] += int(fnm.sum())
            fp_bright[0] += int((lum[fpm] > np.percentile(land, 75)).sum()); fp_bright[1] += int(fpm.sum())
    d = lambda a, b: a / b if b else None
    return {"threshold": t, "n_tiles": len(pairs), "TP": TP, "FP": FP, "FN": FN, "TN": TN,
            "micro_iou": d(TP, TP + FP + FN), "micro_dice": d(2 * TP, 2 * TP + FP + FN), "precision": d(TP, TP + FP), "recall": d(TP, TP + FN),
            "pixel_accuracy": d(TP + TN, TP + FP + FN + TN), "false_positive_rate": d(FP, FP + TN), "false_negative_rate": d(FN, FN + TP),
            "size": {b: {"pixel_recall": d(v[0], v[1]), "gt_pixels": v[1], "components_detected": v[2], "components": v[3],
                         "detection_rate": d(v[2], v[3])} for b, v in acc.items()},
            "boundary_iou_d2": d(*bi), "edge_recall_1px": d(*edge), "interior_recall": d(*inner), "interior_precision": d(*inner_p),
            "fn_share_dim_water(<1.1x land median)": d(*fn_dim), "fp_share_bright_land(>land p75)": d(*fp_bright)}


def tile(name):
    sp, st = name.split("/")
    img = np.asarray(Image.open(ROOT / "dataset" / sp / "images" / f"{st}.png").convert("RGB"))
    gt = np.asarray(Image.open(ROOT / "dataset" / sp / "masks" / f"{st}.png").convert("L")) >= 128
    return img, gt


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--val", nargs="*", default=[]); ap.add_argument("--folds", default="3,0")
    ap.add_argument("--test-production", action="store_true")
    a = ap.parse_args(); out = {}
    for eid in a.val:
        pairs = []
        for f in a.folds.split(","):
            z = np.load(ROOT / f"research/experiments/{eid}/fold{f}/val_probs.npz")
            for p, nm in zip(z["probs"].astype(np.float32) / 255, z["tiles"]):
                img, gt = tile(str(nm)); pairs.append((img, gt, p))
        out[f"{eid} [validation folds {a.folds}]"] = analyse(pairs, 0.5)
    if a.test_production:
        from src.utils.input_validator import validate_satellite_input
        from src.serving import segment_probabilities
        pairs = []
        for p in sorted((ROOT / "dataset/test/images").glob("*.png")):
            v = validate_satellite_input(raw_bytes=p.read_bytes(), filename=p.name)
            img, gt = tile(f"test/{p.stem}"); pairs.append((img, gt, segment_probabilities(v, "fpn")[0]))
        out["PRODUCTION fpn.onnx [R2 test scene, locked tau 0.5]"] = analyse(pairs, 0.5)
    dst = ROOT / "research/reports/size_boundary_analysis.json"
    old = json.loads(dst.read_text()) if dst.exists() else {}
    old.update(out); dst.write_text(json.dumps(old, indent=1))
    for k, r in out.items():
        s = r["size"]
        print(f"{k}\n  IoU {r['micro_iou']:.4f} Dice {r['micro_dice']:.4f} P {r['precision']:.4f} R {r['recall']:.4f} | BIoU {r['boundary_iou_d2']:.4f} "
              f"edge-R {r['edge_recall_1px']:.4f} interior-R {r['interior_recall']:.4f} interior-P {r['interior_precision']:.4f}\n"
              f"  size pixel-recall/detection: " + " | ".join(f"{b} {v['pixel_recall']:.3f}/{v['components_detected']}of{v['components']}" for b, v in s.items()) +
              f"\n  FN dim share {r['fn_share_dim_water(<1.1x land median)']:.3f}  FP bright-land share {r['fp_share_bright_land(>land p75)']:.3f}")


if __name__ == "__main__":
    main()
