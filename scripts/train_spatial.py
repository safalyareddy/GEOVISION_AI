#!/usr/bin/env python3
"""
Leak-free retraining of FPN-ResNet34, with the rules fixed before any result was seen.

Arms:       rgb          same three bands as the current model
            rgbn         + band 4 (near-infrared)
            rgbn_ignore  + training pixels with implausible labels are left out of the loss
Validation: 3 folds. Each fold holds out a 1024 px wide strip of the training scene, and every training tile
            that touches the strip is dropped, so no pixel is shared. Scored on the ORIGINAL masks.
Selection:  the arm with the highest pooled water IoU at threshold 0.5. Threshold: best pooled validation IoU.
Final:      the selected arm, and rgb as a control, are trained on all 360 tiles for the same fixed number of
            epochs, then scored once on the test scene with its original masks.

  python scripts/train_spatial.py --zip a.zip
Finished steps are saved in --work, so an interrupted run continues where it stopped.
"""
import argparse
import io
import json
import random
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import tifffile
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from evaluate import choose_threshold, confusion, water_metrics  # noqa: E402
from src.loss import FocalTverskyLoss  # noqa: E402
from src.models import build_model  # noqa: E402

ARMS, FOLDS, EPOCHS, BATCH, LR, WD, SEED = ("rgb", "rgbn", "rgbn_ignore"), 3, 12, 8, 3e-4, 1e-4, 42
TILE, STRIDE, STRIP = 256, 128, 1024


def load_scene(archive, name):
    x = tifffile.imread(io.BytesIO(archive.read(f"X_{name}.tif")))
    truth = np.squeeze(tifffile.imread(io.BytesIO(archive.read(f"y_{name}.tif")))) > 0
    red, green, nir = x[..., 0], x[..., 1], x[..., 3]
    ndvi, ndwi = (nir - red) / (nir + red), (green - nir) / (green + nir)
    # labelled water that is clearly vegetation, or unlabelled pixels that are clearly open water
    doubtful = np.nan_to_num((truth & (ndvi > 0.3)) | (~truth & (ndwi > 0.1))).astype(bool)
    return np.floor(np.nan_to_num(x) * 255).astype(np.uint8), truth, doubtful


def windows(shape, stride):
    return [(r, c) for r in range(0, shape[0] - TILE + 1, stride) for c in range(0, shape[1] - TILE + 1, stride)]


def fold_tiles(shape, fold):
    lo, hi = fold * STRIP, (fold + 1) * STRIP
    val = [(r, c) for r, c in windows(shape, TILE) if lo <= c and c + TILE <= hi]
    train = [(r, c) for r, c in windows(shape, STRIDE) if c + TILE <= lo or c >= hi]
    return train, val


def cut(arr, tiles):
    return np.stack([arr[r:r + TILE, c:c + TILE] for r, c in tiles])


def to_input(tiles, channels):
    return torch.from_numpy(np.ascontiguousarray(tiles[..., :channels].transpose(0, 3, 1, 2))).float() / 255


def train(arm, scene, tiles, tag):
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)  # noqa: E702
    channels = 3 if arm == "rgb" else 4
    x, y, skip = to_input(cut(scene[0], tiles), channels), cut(scene[1], tiles), cut(scene[2], tiles)
    y = torch.from_numpy(y).float()
    keep = torch.from_numpy(~skip) if arm == "rgbn_ignore" else torch.ones_like(y, dtype=torch.bool)
    model = build_model("fpn", in_channels=channels)
    loss_fn = FocalTverskyLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    steps = len(tiles) // BATCH
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS * steps)
    for epoch in range(EPOCHS):
        model.train()
        start, total, order = time.time(), 0.0, torch.randperm(len(tiles))
        for s in range(steps):
            idx = order[s * BATCH:(s + 1) * BATCH]
            k, flip = int(torch.randint(4, (1,))), bool(torch.randint(2, (1,)))
            aug = lambda t: torch.rot90(t.flip(-1) if flip else t, k, (-2, -1))  # noqa: E731
            logits, target, mask = model(aug(x[idx]))[:, 0], aug(y[idx]), aug(keep[idx])
            loss = loss_fn(logits[mask], target[mask])
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()  # noqa: E702
            total += loss.item()
        print(f"[{tag}] epoch {epoch + 1}/{EPOCHS} loss {total / steps:.4f} ({time.time() - start:.0f}s)", flush=True)
    return model.eval()


def predict(model, x):
    with torch.inference_mode():
        return np.concatenate([torch.sigmoid(model(x[i:i + 8]))[:, 0].numpy() for i in range(0, len(x), 8)])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", type=Path, required=True, help="Kaggle zip (see scripts/rebuild_dataset.py for the URL)")
    ap.add_argument("--work", type=Path, default=ROOT / "checkpoints/spatial")
    ap.add_argument("--out", type=Path, default=ROOT / "results/retraining.json")
    args = ap.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    archive = zipfile.ZipFile(args.zip)
    scene = load_scene(archive, "train")
    shape = scene[1].shape
    report = {"epochs": EPOCHS, "batch": BATCH, "lr": LR, "weight_decay": WD, "seed": SEED,
              "share_of_train_water_labels_ignored": float((scene[2] & scene[1]).sum() / scene[1].sum()),
              "validation": {}, "test": {}}

    for arm in ARMS:
        probs, truths, per_fold = [], [], []
        for fold in range(FOLDS):
            tr, va = fold_tiles(shape, fold)
            cache = args.work / f"val_{arm}_{fold}.npy"
            if not cache.exists():
                model = train(arm, scene, tr, f"{arm} fold {fold}")
                np.save(cache, predict(model, to_input(cut(scene[0], va), 3 if arm == "rgb" else 4)))
            probs.append(np.load(cache))
            truths.append(cut(scene[1], va))
            per_fold.append(water_metrics(confusion(probs[-1] >= 0.5, truths[-1]))["iou"])
        p, t = np.concatenate(probs), np.concatenate(truths)
        threshold = choose_threshold(p, t)
        report["validation"][arm] = {"pooled_at_0.5": water_metrics(confusion(p >= 0.5, t)), "fold_iou_at_0.5": per_fold,
                                     "threshold": threshold, "pooled_at_threshold": water_metrics(confusion(p >= threshold, t))}
        print(arm, json.dumps(report["validation"][arm]), flush=True)

    best = max(ARMS, key=lambda a: report["validation"][a]["pooled_at_0.5"]["iou"])
    report["selected_on_validation"] = best
    print("selected on validation:", best, flush=True)

    trained = {}
    for arm in dict.fromkeys((best, "rgb")):
        path = args.work / f"fpn_{arm}.pth"
        if not path.exists():
            torch.save(train(arm, scene, windows(shape, STRIDE), f"{arm} final").state_dict(), path)
        trained[arm] = path
    test = load_scene(archive, "test")
    tiles = windows(test[1].shape, TILE)
    truth = cut(test[1], tiles)
    for arm, path in trained.items():
        channels = 3 if arm == "rgb" else 4
        model = build_model("fpn", in_channels=channels, encoder_weights=None)
        model.load_state_dict(torch.load(path, weights_only=True))
        p = predict(model.eval(), to_input(cut(test[0], tiles), channels))
        th = report["validation"][arm]["threshold"]
        report["test"][arm] = {"at_0.5": water_metrics(confusion(p >= 0.5, truth)), "threshold": th,
                               "at_val_threshold": water_metrics(confusion(p >= th, truth))}
        print("TEST", arm, json.dumps(report["test"][arm]), flush=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
