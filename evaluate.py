#!/usr/bin/env python3
"""
Water-class evaluation of the saved checkpoints on the held-out test scene.

TP/FP/FN/TN are summed over all pixels of a split, then IoU, F1, precision and recall are computed for the
WATER class. Thresholds are chosen on the validation split only.

  python scripts/rebuild_dataset.py
  python evaluate.py
"""
import argparse
import hashlib
import json
import platform
import random
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from src.models import build_model  # noqa: E402

SEED = 42
REPO = "safalya06/geovision-water-segmentation-models"
PROD, EARLY = "f8ab65762de4676796710569e23cefb23a830444", "0ce5ce58247285c3fe9ce5270c190af8d1952637"
# key, label, architecture, Hub revision, file, SHA-256
CHECKPOINTS = [
    ("unetpp_early", "UNet++ (earliest saved)", "unet_plusplus", EARLY, "unet_plusplus_best.pth",
     "e9ac1bed148e6f3e8926d9008fd3fe6ad490ff8ed1dee6d79b96134ef8712c9b"),
    ("deeplab_early", "DeepLabV3+ (earliest saved)", "deeplabv3_plus", EARLY, "deeplabv3_plus_best.pth",
     "58efb3a365479b99483bfc014c301050306456747396262ef1bec3ea7646201b"),
    ("unetpp", "UNet++ (final)", "unet_plusplus", PROD, "unet_plusplus_best.pth",
     "497e246ef79d87f3b2255cc119e7ab8bd0045d48caf3d4710e9f6738e56c4548"),
    ("deeplab", "DeepLabV3+ (final)", "deeplabv3_plus", PROD, "deeplabv3_plus_best.pth",
     "6c7c6dd4835d29be34b9eda03bdfca878914749a526c44cade99906cc1b1b827"),
    ("fpn", "FPN (final)", "fpn", PROD, "fpn_best.pth",
     "d21fa18c36beabdb0b139364d347a6e97c1cc00e83e9ba92630e9a7795119eb1"),
]
ONNX = ("fpn", PROD, "serving/v1/fpn.onnx", "66f030a847837c466b924ed4a5f8a2bf0c76e89b6051f1bc097e7e35f378e781")
THRESHOLDS = [round(0.05 * i, 2) for i in range(1, 20)]


def confusion(pred, truth):
    """Pixel counts with water as the positive class. Inputs are boolean arrays."""
    return {"tp": int((pred & truth).sum()), "fp": int((pred & ~truth).sum()),
            "fn": int((~pred & truth).sum()), "tn": int((~pred & ~truth).sum())}


def water_metrics(c):
    """Water-class metrics from summed counts. Precision is None when nothing is predicted as water."""
    tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]
    div = lambda a, b: a / b if b else None  # noqa: E731
    return {**c, "iou": div(tp, tp + fp + fn), "f1": div(2 * tp, 2 * tp + fp + fn), "precision": div(tp, tp + fp),
            "recall": div(tp, tp + fn), "pixel_accuracy": div(tp + tn, tp + fp + fn + tn)}


def choose_threshold(probs, truth):
    """Threshold with the best water IoU. Call with validation data only. Ties go to the lowest threshold."""
    return max(THRESHOLDS, key=lambda t: water_metrics(confusion(probs >= t, truth))["iou"] or 0.0)


def load_split(root, split):
    paths = sorted((root / split / "images").glob("*.png"))
    if not paths:
        sys.exit(f"No tiles in {root / split}. Run: python scripts/rebuild_dataset.py")
    images = np.stack([np.asarray(Image.open(p).convert("RGB")) for p in paths])
    masks = np.stack([np.asarray(Image.open(root / split / "masks" / p.name).convert("L")) for p in paths])
    if images.shape[1:3] != (256, 256) or masks.shape != images.shape[:3]:
        sys.exit(f"{split}: expected 256x256 tiles with matching masks")  # nothing is ever resized here
    if not set(np.unique(masks)) <= {0, 255}:
        sys.exit(f"{split}: masks must contain only 0 and 255")
    return {"stems": [p.stem for p in paths], "images": images, "truth": masks == 255,
            "nodata": (images == 0).all(-1),
            "x": np.ascontiguousarray(images.transpose(0, 3, 1, 2).astype(np.float32) / 255.0)}


def fetch(revision, name, sha, cache):
    from huggingface_hub import hf_hub_download
    path = Path(hf_hub_download(REPO, name, revision=revision, cache_dir=cache))
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
        sys.exit(f"SHA-256 mismatch: {path}")
    return path


def predict(model, x):
    with torch.inference_mode():
        return np.concatenate([torch.sigmoid(model(torch.from_numpy(x[i:i + 6])))[:, 0].numpy()
                               for i in range(0, len(x), 6)])


def overlap_with_train(manifest):
    """Share of validation pixels that also lie inside a training tile (both are cut from the same scene)."""
    tiles = json.loads(manifest.read_text())["tiles"]
    covered = np.zeros((4096, 4096), bool)
    for t in (t for t in tiles if t["split"] == "train"):
        covered[t["row"]:t["row"] + 256, t["col"]:t["col"] + 256] = True
    return float(np.mean([covered[t["row"]:t["row"] + 256, t["col"]:t["col"] + 256].mean()
                          for t in tiles if t["split"] == "val"]))


def save_examples(data, probs, threshold, out):
    """Six tiles picked by rule: the 2 lowest-IoU tiles with at least 1% water, and 4 evenly spaced by rank above them."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out.mkdir(parents=True, exist_ok=True)
    ranked = []
    for i, truth in enumerate(data["truth"]):
        if truth.mean() >= 0.01:
            ranked.append((water_metrics(confusion(probs[i] >= threshold, truth))["iou"], i))
    ranked.sort()
    picks = [("failure", *ranked[0]), ("failure", *ranked[1])]
    picks += [("example", *ranked[j]) for j in np.linspace(len(ranked) // 3, len(ranked) - 1, 4).astype(int)]
    rows = []
    for n, (kind, iou, i) in enumerate(picks, 1):
        fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.9))
        shown = np.clip(data["images"][i] / max(np.percentile(data["images"][i], 99.5), 1), 0, 1)
        for ax, im, title in zip(axes, (shown, data["truth"][i], probs[i] >= threshold),
                                 ("Input (brightened for display)", "True mask", "FPN prediction")):
            ax.imshow(im, cmap=None if im.ndim == 3 else "gray", vmin=0, vmax=1)
            ax.set_title(title)
            ax.axis("off")
        fig.suptitle(f"{data['stems'][i]}: water IoU {iou:.4f} ({kind})")
        fig.tight_layout()
        name = f"{n}_{kind}_{data['stems'][i]}.png"
        fig.savefig(out / name, dpi=110)
        plt.close(fig)
        rows.append({"file": f"examples/{name}", "stem": data["stems"][i], "kind": kind, "iou": iou})
    return rows


def run_onnx(path, x, torch_probs, truth, repeats):
    """Compare ONNX with PyTorch on every test tile, then time single-tile CPU inference."""
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    for _ in range(10):
        sess.run(None, {name: x[:1]})
    times, logits = [], None
    for _ in range(repeats):
        outs = []
        for i in range(len(x)):
            start = time.perf_counter()
            outs.append(sess.run(None, {name: x[i:i + 1]})[0])
            times.append((time.perf_counter() - start) * 1000)
        logits = np.concatenate(outs)
    probs = 1 / (1 + np.exp(-logits[:, 0].astype(np.float64)))
    return {"max_abs_probability_difference": float(np.abs(probs - torch_probs).max()),
            "differing_mask_pixels_at_0.5": int(((probs >= 0.5) != (torch_probs >= 0.5)).sum()),
            "test_at_0.5": water_metrics(confusion(probs >= 0.5, truth)),
            "mean_ms_per_tile": float(np.mean(times)), "median_ms_per_tile": float(np.median(times)),
            "p95_ms_per_tile": float(np.percentile(times, 95)), "timed_runs": len(times)}


def cpu_name():
    try:
        return next(line.split(":", 1)[1].strip() for line in open("/proc/cpuinfo") if line.startswith("model name"))
    except (OSError, StopIteration):
        return platform.processor() or platform.machine()


def table_row(label, threshold, m):
    pct = lambda v: "n/a" if v is None else f"{v:.2%}"  # noqa: E731
    return (f"| {label} | {threshold} | {m['iou']:.4f} | {m['f1']:.4f} | {pct(m['precision'])} | {pct(m['recall'])} "
            f"| {pct(m['pixel_accuracy'])} |")


def to_markdown(r):
    lines = ["# Water segmentation results", "",
             "Generated by `python evaluate.py`. All metrics are for the water class, from pixel counts summed over "
             f"the {r['splits']['test']['tiles']} test tiles.", "", "## Test results", "",
             "| Model | Threshold | Water IoU | Water F1 | Precision | Recall | Pixel accuracy |",
             "|---|---|---|---|---|---|---|", table_row("All no-water baseline", "n/a", r["baseline_test"])]
    for m in r["models"].values():
        lines.append(table_row(m["label"], "0.50", m["test_at_0.5"]))
        lines.append(table_row(m["label"], f"{m['val_threshold']:.2f} (from val)", m["test_at_val_threshold"]))
    lines += ["", "## Splits", "", "| Split | Tiles | Water pixels | No-data pixels |", "|---|---|---|---|"]
    lines += [f"| {k} | {s['tiles']} | {s['water_percent']:.2f}% | {s['nodata_pixels']:,} |"
              for k, s in r["splits"].items()]
    o = r["onnx"]
    lines += ["", f"**{r['val_pixels_also_in_train']:.0%} of validation pixels also appear in training tiles**, so the "
              "validation-chosen thresholds are unreliable and validation scores are not reported as performance.", "",
              "No-data pixels are black in the images and labelled no-water. They are counted above. "
              "`metrics.json` also has every result with them excluded.", "", "## ONNX (FPN)", "",
              f"- Mean CPU time per tile: {o['mean_ms_per_tile']:.2f} ms (median {o['median_ms_per_tile']:.2f} ms, "
              f"{o['timed_runs']} runs, {r['environment']['cpu']}, {r['environment']['cpu_count']} CPUs)",
              f"- Largest probability difference from PyTorch: {o['max_abs_probability_difference']:.2e}",
              f"- Mask pixels that differ at 0.5: {o['differing_mask_pixels_at_0.5']}", ""]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=ROOT / "dataset")
    ap.add_argument("--out", type=Path, default=ROOT / "results")
    ap.add_argument("--cache", default=None, help="Hugging Face cache directory")
    ap.add_argument("--timing-repeats", type=int, default=3)
    args = ap.parse_args()
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)

    data = {s: load_split(args.data, s) for s in ("train", "val", "test")}
    val, test = data["val"], data["test"]
    valid = ~test["nodata"]
    report = {"seed": SEED, "splits": {}, "models": {},
              "val_pixels_also_in_train": overlap_with_train(ROOT / "config/split_manifest.json"),
              "baseline_test": water_metrics(confusion(np.zeros_like(test["truth"]), test["truth"])),
              "environment": {"cpu": cpu_name(), "cpu_count": torch.get_num_threads(), "python": platform.python_version(),
                              "torch": torch.__version__, "onnxruntime": ort.__version__}}
    for s, d in data.items():
        report["splits"][s] = {"tiles": len(d["stems"]), "pixels": int(d["truth"].size),
                               "water_pixels": int(d["truth"].sum()),
                               "water_percent": float(100 * d["truth"].mean()),
                               "nodata_pixels": int(d["nodata"].sum()),
                               "water_labelled_on_nodata": int((d["nodata"] & d["truth"]).sum())}

    fpn_probs = None
    for key, label, arch, revision, name, sha in CHECKPOINTS:
        state = torch.load(fetch(revision, name, sha, args.cache), map_location="cpu", weights_only=True)
        model = build_model(arch, encoder_weights=None)
        model.load_state_dict(state.get("state_dict", state), strict=True)
        model.eval()
        threshold = choose_threshold(predict(model, val["x"]), val["truth"])
        probs = predict(model, test["x"])
        result = {"label": label, "sha256": sha, "hub_revision": revision, "val_threshold": threshold}
        for tag, t in (("0.5", 0.5), ("val_threshold", threshold)):
            result[f"test_at_{tag}"] = water_metrics(confusion(probs >= t, test["truth"]))
            result[f"test_at_{tag}_excluding_nodata"] = water_metrics(
                confusion((probs >= t)[valid], test["truth"][valid]))
        report["models"][key] = result
        print(f"{label}: test water IoU {result['test_at_0.5']['iou']:.4f} at 0.5")
        if key == ONNX[0]:
            fpn_probs = probs

    report["onnx"] = run_onnx(fetch(*ONNX[1:], args.cache), test["x"], fpn_probs, test["truth"], args.timing_repeats)
    report["examples"] = save_examples(test, fpn_probs, 0.5, args.out / "examples")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    (args.out / "metrics.md").write_text(to_markdown(report))
    print(to_markdown(report))


if __name__ == "__main__":
    main()
