#!/usr/bin/env python3
"""
GeoVision AI — reproducible segmentation experiments on leak-free spatial folds.

  python research/train.py --config research/configs/E00_baseline_fpn_ft.json --fold 3
  python research/train.py --config ... --fold all --epochs 20 --save-checkpoint     # final fit on all of scene R1
  python research/train.py --config ... --fold all --epochs 20 --save-checkpoint --evaluate-test   # final, authorised

Protocol
- Data: scene R1 = the 360 original train+val tiles (50 %-overlapping windows of one scene); scene R2 = the 54
  test tiles (a different region). Folds come from research/splits/r1_spatial_folds.csv.
- Model selection, early stopping and threshold selection use ONLY the fold's validation block of R1
  (metric tiles are non-overlapping). R2 (test) is evaluated only with --evaluate-test, once per final model.
- Metrics (water class, mask >= 128): micro = pooled TP/FP/FN/TN; macro = per-tile mean over tiles where
  TP+FP+FN > 0; no smoothing.
- Every run appends a line to research/experiments/registry.jsonl; failed runs are recorded too.
"""
import argparse, json, math, os, random, sys, time, traceback, platform, hashlib
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
EXP_DIR = ROOT / "research" / "experiments"
CKPT_DIR = ROOT / "research" / "checkpoints"
THRESHOLDS = [round(t, 2) for t in np.arange(0.20, 0.801, 0.05)]


# ----------------------------------------------------------------------------- data
def load_tiles():
    import csv
    folds = list(csv.DictReader(open(ROOT / "research/splits/r1_spatial_folds.csv")))
    names = sorted({r["tile"] for r in folds})
    def load(k):
        sp, st = k.split("/")
        img = np.asarray(Image.open(ROOT / "dataset" / sp / "images" / f"{st}.png").convert("RGB"), np.uint8)
        msk = (np.asarray(Image.open(ROOT / "dataset" / sp / "masks" / f"{st}.png").convert("L")) >= 128).astype(np.uint8)
        return img, msk
    r1 = {k: load(k) for k in names}
    r2 = {f"test/{p.stem}": load(f"test/{p.stem}") for p in sorted((ROOT / "dataset/test/images").glob("*.png"))}
    return r1, r2, folds


def normalize(x, mode):
    """x: (N,3,H,W) float in [0,1]."""
    if mode == "none":
        return x
    if mode == "per_image":
        m = x.mean(dim=(2, 3), keepdim=True); s = x.std(dim=(2, 3), keepdim=True)
        return (x - m) / (s + 1e-3)
    raise ValueError(mode)


def augment(img, msk, cfg, rng):
    """img float32 (H,W,3) in [0,1], msk uint8 (H,W). Geometric ops are applied identically to both."""
    a = cfg.get("augment", {})
    if a.get("d4", True):
        k = rng.integers(4); img, msk = np.rot90(img, k), np.rot90(msk, k)
        if rng.random() < 0.5:
            img, msk = img[:, ::-1], msk[:, ::-1]
    if a.get("scale_crop") and rng.random() < a["scale_crop"].get("p", 0.5):
        lo, hi = a["scale_crop"]["scale"]
        s = rng.uniform(lo, hi); n = max(32, int(round(256 * math.sqrt(s))))
        y, x = rng.integers(0, 256 - n + 1), rng.integers(0, 256 - n + 1)
        img = np.asarray(Image.fromarray((img[y:y + n, x:x + n] * 255).astype(np.uint8)).resize((256, 256), Image.BILINEAR), np.float32) / 255
        msk = np.asarray(Image.fromarray(np.ascontiguousarray(msk[y:y + n, x:x + n])).resize((256, 256), Image.NEAREST))
    r = a.get("radiometric")
    if r and rng.random() < r.get("p", 0.8):
        img = img * rng.uniform(*r.get("brightness", [1, 1]))
        if r.get("channel_gain"):
            img = img * rng.uniform(1 - r["channel_gain"], 1 + r["channel_gain"], size=3)
        c = rng.uniform(*r.get("contrast", [1, 1])); mu = img.mean()
        img = (img - mu) * c + mu
        img = np.clip(img, 0, 1) ** rng.uniform(*r.get("gamma", [1, 1]))
        if r.get("noise_std"):
            img = img + rng.normal(0, r["noise_std"], img.shape)
        if r.get("quantize_levels") and rng.random() < 0.5:          # simulates coarse 8-bit export (as in scene R2)
            step = 1.0 / rng.integers(r["quantize_levels"][0], r["quantize_levels"][1])
            img = np.round(img / step) * step
    return np.clip(np.ascontiguousarray(img), 0, 1).astype(np.float32), np.ascontiguousarray(msk)


# ----------------------------------------------------------------------------- losses
def make_loss(cfg):
    name, p = cfg["loss"], cfg.get("loss_params", {})
    def soft_stats(logits, t):
        pr = torch.sigmoid(logits)
        return (pr * t).sum(), (pr * (1 - t)).sum(), ((1 - pr) * t).sum()
    def tversky(logits, t, a, b):
        tp, fp, fn = soft_stats(logits, t)
        return 1 - (tp + 1e-6) / (tp + a * fp + b * fn + 1e-6)
    def dice(logits, t):
        return tversky(logits, t, 0.5, 0.5)
    def bce(logits, t):
        pw = p.get("pos_weight")
        return F.binary_cross_entropy_with_logits(logits, t, pos_weight=torch.tensor(pw, device=logits.device) if pw else None)
    def focal(logits, t):
        g, al = p.get("gamma", 2.0), p.get("alpha", 0.75)
        ce = F.binary_cross_entropy_with_logits(logits, t, reduction="none"); pt = torch.exp(-ce)
        return ((al * t + (1 - al) * (1 - t)) * (1 - pt) ** g * ce).mean()
    def edge_bce(logits, t):
        # BCE weighted 1 + lam on pixels within ~1 px of a water/land boundary (incl. whole 1-2 px wide channels)
        dil = F.max_pool2d(t, 3, 1, 1); ero = -F.max_pool2d(-t, 3, 1, 1)
        wmap = 1.0 + p.get("edge_lambda", 4.0) * (dil - ero)
        return (F.binary_cross_entropy_with_logits(logits, t, reduction="none") * wmap).sum() / wmap.sum()
    def lovasz(logits, t):
        import segmentation_models_pytorch as smp
        return smp.losses.LovaszLoss(mode="binary", per_image=False)(logits, t)
    table = {
        "bce": bce, "dice": dice, "focal": focal, "lovasz": lovasz,
        "tversky": lambda l, t: tversky(l, t, p.get("alpha", 0.3), p.get("beta", 0.7)),
        "focal_tversky": lambda l, t: tversky(l, t, p.get("alpha", 0.3), p.get("beta", 0.7)) ** (1 / p.get("gamma", 1.333)),
        "bce_dice": lambda l, t: p.get("w_bce", 0.5) * bce(l, t) + p.get("w_dice", 0.5) * dice(l, t),
        "bce_lovasz": lambda l, t: p.get("w_bce", 0.5) * bce(l, t) + p.get("w_lovasz", 0.5) * lovasz(l, t),
        "focal_dice": lambda l, t: p.get("w_focal", 0.5) * focal(l, t) + p.get("w_dice", 0.5) * dice(l, t),
        "focal_tversky_edgebce": lambda l, t: tversky(l, t, p.get("alpha", 0.3), p.get("beta", 0.7)) ** (1 / p.get("gamma", 1.333))
                                              + p.get("w_edge", 0.5) * edge_bce(l, t),
    }
    return table[name]


# ----------------------------------------------------------------------------- model
def build(cfg):
    import segmentation_models_pytorch as smp
    arch = {"fpn": smp.FPN, "unet": smp.Unet, "unet_plusplus": smp.UnetPlusPlus, "deeplabv3_plus": smp.DeepLabV3Plus}[cfg["arch"]]
    kw = dict(encoder_name=cfg.get("encoder", "resnet34"), encoder_weights=cfg.get("encoder_weights", "imagenet"), in_channels=3, classes=1)
    kw.update(cfg.get("arch_kwargs", {}))
    return arch(**kw)


class Wrapped(torch.nn.Module):
    """Normalisation (and optional internal input upsampling) inside the model, so the exported graph keeps the
    production input contract: (N,3,256,256) RGB/255 in, (N,1,256,256) logits out."""
    def __init__(self, net, norm, input_scale=1):
        super().__init__(); self.net, self.norm, self.input_scale = net, norm, input_scale

    def forward(self, x):
        x = normalize(x, self.norm)
        if self.input_scale != 1:
            h, w = x.shape[-2:]
            y = self.net(F.interpolate(x, scale_factor=self.input_scale, mode="bilinear", align_corners=False))
            return F.interpolate(y, size=(h, w), mode="bilinear", align_corners=False)
        return self.net(x)


# ----------------------------------------------------------------------------- metrics
def counts(prob, gt, t):
    pr = prob >= t
    tp = int((pr & gt).sum()); fp = int((pr & ~gt).sum()); fn = int((~pr & gt).sum())
    return tp, fp, fn, int(pr.size - tp - fp - fn)


def metrics(probs, gts, t):
    TP = FP = FN = TN = 0; di = []; io = []; empty = 0
    for p, g in zip(probs, gts):
        tp, fp, fn, tn = counts(p, g, t); TP += tp; FP += fp; FN += fn; TN += tn
        empty += int(not g.any())
        if tp + fp + fn:
            di.append(2 * tp / (2 * tp + fp + fn)); io.append(tp / (tp + fp + fn))
    d = lambda a, b: a / b if b else float("nan")
    return {"threshold": t, "n_images": len(gts), "n_empty_masks": empty, "TP": TP, "FP": FP, "FN": FN, "TN": TN,
            "micro_iou": d(TP, TP + FP + FN), "micro_dice": d(2 * TP, 2 * TP + FP + FN), "precision": d(TP, TP + FP),
            "recall": d(TP, TP + FN), "pixel_accuracy": d(TP + TN, TP + FP + FN + TN),
            "background_iou": d(TN, TN + FP + FN), "macro_iou": float(np.mean(io)) if io else float("nan"),
            "macro_dice": float(np.mean(di)) if di else float("nan"), "n_macro_defined": len(io)}


@torch.no_grad()
def predict(model, imgs, device, tta=False, bs=16):
    model.eval(); out = []
    for i in range(0, len(imgs), bs):
        x = torch.from_numpy(np.stack(imgs[i:i + bs]).astype(np.float32).transpose(0, 3, 1, 2) / 255).to(device)
        if tta:
            acc = 0
            for k in range(4):
                for fl in (False, True):
                    xx = torch.rot90(x, k, (2, 3)); xx = torch.flip(xx, (3,)) if fl else xx
                    y = torch.sigmoid(model(xx))
                    y = torch.flip(y, (3,)) if fl else y
                    acc = acc + torch.rot90(y, -k, (2, 3))
            p = acc / 8
        else:
            p = torch.sigmoid(model(x))
        out.append(p[:, 0].float().cpu().numpy())
    return np.concatenate(out)


# ----------------------------------------------------------------------------- training
def run(cfg, fold, epochs_override=None, save_ckpt=False, evaluate_test=False, tta_eval=False):
    seed = cfg.get("seed", 42)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    r1, r2, folds = load_tiles()
    if fold == "all":
        tr = sorted(r1); va = []
    else:
        roles = {r["tile"]: r["role"] for r in folds if r["fold"] == str(fold)}
        tr = sorted(k for k, r in roles.items() if r == "train"); va = sorted(k for k, r in roles.items() if r == "val_metric")
    tag = f"fold{fold}"
    out = EXP_DIR / cfg["exp_id"] / tag; out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=1))

    model = Wrapped(build(cfg), cfg.get("normalization", "none"), cfg.get("input_scale", 1)).to(device)
    params = sum(p.numel() for p in model.parameters())
    loss_fn = make_loss(cfg)
    epochs = epochs_override or cfg.get("epochs", 40)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.get("lr", 4e-4), weight_decay=cfg.get("weight_decay", 1e-4))
    bs = cfg.get("batch_size", 8); steps = max(1, math.ceil(len(tr) / bs)); warm = cfg.get("warmup_epochs", 1) * steps
    total = epochs * steps
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else
                                              0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))) * 0.99 + 0.01)
    rng = np.random.default_rng(seed)
    w = np.array([1.0 + cfg.get("water_oversample", 0.0) * float(r1[k][1].any()) for k in tr]); w /= w.sum()
    best = (-1.0, -1); patience = cfg.get("patience", 8); history = []; best_state = None; t_start = time.time()
    va_imgs = [r1[k][0] for k in va]; va_gts = [r1[k][1].astype(bool) for k in va]
    for ep in range(1, epochs + 1):
        model.train(); t0 = time.time(); tot = 0.0; gn = 0.0
        order = rng.choice(len(tr), size=len(tr), replace=True, p=w) if cfg.get("water_oversample") else rng.permutation(len(tr))
        for i in range(0, len(order), bs):
            batch = [augment(r1[tr[j]][0].astype(np.float32) / 255, r1[tr[j]][1], cfg, rng) for j in order[i:i + bs]]
            x = torch.from_numpy(np.stack([b[0] for b in batch]).transpose(0, 3, 1, 2)).to(device)
            y = torch.from_numpy(np.stack([b[1] for b in batch])[:, None].astype(np.float32)).to(device)
            logits = model(x); loss = loss_fn(logits, y)
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at epoch {ep}")
            opt.zero_grad(); loss.backward()
            gn = max(gn, float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.get("grad_clip", 1.0))))
            opt.step(); sched.step(); tot += float(loss) * len(batch)
        rec = {"epoch": ep, "train_loss": tot / len(order), "max_grad_norm": gn, "lr": sched.get_last_lr()[0], "sec": round(time.time() - t0, 1)}
        if va:
            probs = predict(model, va_imgs, device)
            m = metrics(probs, va_gts, 0.5)
            with torch.no_grad():
                vl = float(np.mean([float(loss_fn(torch.logit(torch.from_numpy(np.clip(p, 1e-6, 1 - 1e-6)))[None, None], torch.from_numpy(g.astype(np.float32))[None, None])) for p, g in zip(probs, va_gts)]))
            rec.update(val_loss=vl, val_iou=m["micro_iou"], val_dice=m["micro_dice"], val_precision=m["precision"],
                       val_recall=m["recall"], val_pred_water_pct=100 * (m["TP"] + m["FP"]) / (256 * 256 * len(va)))
            if m["micro_iou"] > best[0]:
                best = (m["micro_iou"], ep); best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        history.append(rec)
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}), flush=True)
        if va and ep - best[1] >= patience:
            break
    train_sec = time.time() - t_start
    import csv
    with open(out / "history.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=sorted({k for h in history for k in h})); wr.writeheader(); wr.writerows(history)
    summary = {"exp_id": cfg["exp_id"], "fold": fold, "n_train": len(tr), "n_val_metric": len(va), "params": params,
               "epochs_run": len(history), "train_seconds": round(train_sec, 1), "device": str(device),
               "hardware": platform.platform(), "torch": torch.__version__, "seed": seed}
    if va:
        model.load_state_dict(best_state)
        probs = predict(model, va_imgs, device)
        sweep = [metrics(probs, va_gts, t) for t in THRESHOLDS]
        bi = max(sweep, key=lambda m: m["micro_iou"])
        summary.update(best_epoch=best[1], val_at_0_5=metrics(probs, va_gts, 0.5), val_best_threshold=bi["threshold"],
                       val_at_best_threshold=bi, val_threshold_sweep=[{k: m[k] for k in ("threshold", "micro_iou", "micro_dice", "precision", "recall")} for m in sweep])
        np.savez_compressed(out / "val_probs.npz", probs=(probs * 255).round().astype(np.uint8), tiles=np.array(va))
        if tta_eval:
            pt = predict(model, va_imgs, device, tta=True)
            summary["val_tta_at_0_5"] = metrics(pt, va_gts, 0.5)
            summary["val_tta_best"] = max((metrics(pt, va_gts, t) for t in THRESHOLDS), key=lambda m: m["micro_iou"])
    if save_ckpt:
        CKPT_DIR.mkdir(parents=True, exist_ok=True)
        ck = CKPT_DIR / f"{cfg['exp_id']}_{tag}.pth"
        torch.save({"state_dict": model.state_dict(), "config": cfg, "fold": fold, "epochs": len(history)}, ck)
        summary["checkpoint"] = str(ck.relative_to(ROOT)); summary["checkpoint_sha256"] = hashlib.sha256(ck.read_bytes()).hexdigest()
    if evaluate_test:
        thr = cfg.get("frozen_threshold")
        if thr is None:
            raise SystemExit("--evaluate-test requires a validation-derived 'frozen_threshold' in the config")
        te_names = sorted(r2); te_imgs = [r2[k][0] for k in te_names]; te_gts = [r2[k][1].astype(bool) for k in te_names]
        t0 = time.time(); pt = predict(model, te_imgs, device, tta=cfg.get("tta", False))
        summary["test_R2"] = {"at_frozen_threshold": metrics(pt, te_gts, thr), "at_0_5": metrics(pt, te_gts, 0.5),
                              "frozen_threshold": thr, "tta": cfg.get("tta", False),
                              "split": "54 tiles of scene R2 (one region; previously inspected during development)"}
        np.savez_compressed(out / "test_probs.npz", probs=(pt * 255).round().astype(np.uint8), tiles=np.array(te_names))
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True); ap.add_argument("--fold", default="3")
    ap.add_argument("--epochs", type=int); ap.add_argument("--save-checkpoint", action="store_true")
    ap.add_argument("--evaluate-test", action="store_true"); ap.add_argument("--tta-eval", action="store_true")
    a = ap.parse_args()
    cfg = json.loads(a.config.read_text())
    fold = a.fold if a.fold == "all" else int(a.fold)
    rec = {"time": datetime.now(timezone.utc).isoformat(), "exp_id": cfg["exp_id"], "fold": a.fold, "config": cfg}
    try:
        s = run(cfg, fold, a.epochs, a.save_checkpoint, a.evaluate_test, a.tta_eval)
        rec.update(status="completed", summary={k: v for k, v in s.items() if k != "val_threshold_sweep"})
    except Exception as e:
        rec.update(status="failed", error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()[-2000:])
        print(rec["trace"], file=sys.stderr)
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    with open(EXP_DIR / "registry.jsonl", "a") as f:
        f.write(json.dumps(rec, default=float) + "\n")
    if rec["status"] != "completed":
        sys.exit(1)


if __name__ == "__main__":
    main()
