#!/usr/bin/env python3
"""
Aggregate research/experiments/*/fold*/summary.json (validation = spatial R1 blocks only).

  python research/summarize.py [--folds 3,0] [--baseline E00_baseline_fpn_focaltversky]

Outputs (all values copied from the recorded summaries, never recomputed):
  research/experiments/results_per_fold.csv     one row per experiment x fold
  research/experiments/results_aggregate.csv    mean, sample std and fold-wise values per experiment
  research/experiments/results_aggregate.json   same, plus per-fold delta vs the baseline and a consistency flag
Runs with fewer than 5 epochs (smoke tests) are kept on disk but excluded.
"""
import argparse, csv, json, statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "research/experiments"
KEYS = ["micro_iou", "micro_dice", "precision", "recall", "pixel_accuracy", "macro_iou", "macro_dice"]

ap = argparse.ArgumentParser(); ap.add_argument("--folds", default="3,0"); ap.add_argument("--baseline", default="E00_baseline_fpn_focaltversky")
a = ap.parse_args(); folds = [int(f) for f in a.folds.split(",")]

runs = defaultdict(dict)
for s in sorted(EXP.glob("*/fold[0-9]/summary.json")):
    d = json.loads(s.read_text())
    if d.get("epochs_run", 0) >= 5 and "val_at_0_5" in d:
        d["_cfg"] = json.loads((s.parent / "config.json").read_text()); runs[d["exp_id"]][d["fold"]] = d

per_fold = []
for eid, bf in sorted(runs.items()):
    for f, d in sorted(bf.items()):
        c = d["_cfg"]; v = d["val_at_0_5"]; b = d["val_at_best_threshold"]
        per_fold.append({"exp_id": eid, "fold": f, "arch": c["arch"], "encoder": c.get("encoder"), "loss": c["loss"], "seed": c.get("seed"),
                         "lr": c.get("lr"), "input_scale": c.get("input_scale", 1), "normalization": c.get("normalization", "none"),
                         **{f"{k}@0.5": round(v[k], 5) for k in KEYS},
                         "best_threshold": d["val_best_threshold"], **{f"{k}@best": round(b[k], 5) for k in KEYS[:5]},
                         "TP": v["TP"], "FP": v["FP"], "FN": v["FN"], "TN": v["TN"], "n_tiles": v["n_images"], "empty_masks": v["n_empty_masks"],
                         "best_epoch": d["best_epoch"], "epochs_run": d["epochs_run"], "train_minutes": round(d["train_seconds"] / 60, 1),
                         "params": d["params"], "checkpoint": d.get("checkpoint", "not saved (screening run; val probabilities saved)"),
                         "run_dir": f"research/experiments/{eid}/fold{f}"})
with open(EXP / "results_per_fold.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(per_fold[0])); w.writeheader(); w.writerows(per_fold)

base = runs.get(a.baseline, {})
agg = []
for eid, bf in sorted(runs.items()):
    if not all(f in bf for f in folds):
        continue
    row = {"exp_id": eid, "folds": a.folds, "description": bf[folds[0]]["_cfg"].get("description", "")}
    for k in KEYS[:5]:
        vals = [bf[f]["val_at_0_5"][k] for f in folds]
        row[f"{k}_mean"] = round(statistics.mean(vals), 4); row[f"{k}_std"] = round(statistics.stdev(vals), 4) if len(vals) > 1 else 0.0
        row[f"{k}_by_fold"] = "/".join(f"{x:.4f}" for x in vals)
    bt = [bf[f]["val_at_best_threshold"]["micro_iou"] for f in folds]
    row["iou@best_tau_mean"] = round(statistics.mean(bt), 4); row["best_tau_by_fold"] = "/".join(str(bf[f]["val_best_threshold"]) for f in folds)
    row["train_minutes_total"] = round(sum(bf[f]["train_seconds"] for f in folds) / 60, 1)
    if base and all(f in base for f in folds):
        deltas = {k: [bf[f]["val_at_0_5"][k] - base[f]["val_at_0_5"][k] for f in folds] for k in KEYS[:4]}
        row["delta_iou_vs_E00_by_fold"] = "/".join(f"{x:+.4f}" for x in deltas["micro_iou"])
        row["delta_iou_vs_E00_mean"] = round(statistics.mean(deltas["micro_iou"]), 4)
        row["iou_better_in_all_folds"] = all(x > 0 for x in deltas["micro_iou"])
        row["worst_fold_delta"] = {k: round(min(v), 4) for k, v in deltas.items()}
    agg.append(row)
agg.sort(key=lambda r: -r["micro_iou_mean"])
(EXP / "results_aggregate.json").write_text(json.dumps(agg, indent=1))
flat = [{k: (json.dumps(v) if isinstance(v, dict) else v) for k, v in r.items() if k != "description"} for r in agg]
with open(EXP / "results_aggregate.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=sorted({k for r in flat for k in r}, key=lambda k: list(flat[0]).index(k) if k in flat[0] else 99)); w.writeheader(); w.writerows(flat)
print(f"{'exp_id':32s} IoU mean±std      Dice   Prec   Rec    PixAcc  IoU by fold      dIoU vs E00 by fold  all-folds-better")
for r in agg:
    print(f"{r['exp_id']:32s} {r['micro_iou_mean']:.4f}±{r['micro_iou_std']:.4f}  {r['micro_dice_mean']:.4f} {r['precision_mean']:.4f} "
          f"{r['recall_mean']:.4f} {r['pixel_accuracy_mean']:.4f}  {r['micro_iou_by_fold']:16s} {r.get('delta_iou_vs_E00_by_fold', ''):20s} {r.get('iou_better_in_all_folds', '')}")
