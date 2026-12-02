#!/usr/bin/env python3
"""Plots from recorded experiment outputs (never recomputes or edits metrics).

  python research/make_plots.py E00_baseline_fpn_focaltversky E13_arch_unet ...   -> research/reports/figures/
"""
import csv, json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "research/reports/figures"; FIG.mkdir(parents=True, exist_ok=True)
ids = sys.argv[1:]

def runs(eid):
    for d in sorted((ROOT / "research/experiments" / eid).glob("fold[0-9]")):
        if (d / "summary.json").exists() and (d / "history.csv").exists():
            s = json.loads((d / "summary.json").read_text())
            if s.get("epochs_run", 0) >= 5 and "val_at_0_5" in s:
                yield d.name, s, list(csv.DictReader(open(d / "history.csv")))

# 1. learning curves
fig, ax = plt.subplots(len(ids), 2, figsize=(11, 3 * len(ids)), squeeze=False)
for i, eid in enumerate(ids):
    for fold, s, h in runs(eid):
        ep = [int(r["epoch"]) for r in h]
        ax[i][0].plot(ep, [float(r["train_loss"]) for r in h], label=f"{fold} train")
        ax[i][0].plot(ep, [float(r["val_loss"]) for r in h], "--", label=f"{fold} val")
        ax[i][1].plot(ep, [float(r["val_iou"]) for r in h], label=f"{fold} (best ep {s['best_epoch']})")
    ax[i][0].set_title(f"{eid}: loss"); ax[i][1].set_title(f"{eid}: validation IoU @0.5 (spatial block)")
    ax[i][0].legend(fontsize=7); ax[i][1].legend(fontsize=7); ax[i][1].set_xlabel("epoch")
fig.tight_layout(); fig.savefig(FIG / "learning_curves.png", dpi=110); plt.close(fig)

# 2. threshold sensitivity + PR on validation
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for eid in ids:
    for fold, s, _ in runs(eid):
        sw = s["val_threshold_sweep"]
        ax[0].plot([r["threshold"] for r in sw], [r["micro_iou"] for r in sw], label=f"{eid[:14]} {fold}")
        ax[1].plot([r["recall"] for r in sw], [r["precision"] for r in sw], ".-", label=f"{eid[:14]} {fold}")
ax[0].set_xlabel("threshold"); ax[0].set_ylabel("validation micro IoU"); ax[0].set_title("Threshold sensitivity (validation only)")
ax[1].set_xlabel("recall"); ax[1].set_ylabel("precision"); ax[1].set_title("Precision-recall over thresholds 0.20-0.80 (validation)")
ax[0].legend(fontsize=6); fig.tight_layout(); fig.savefig(FIG / "threshold_and_pr_validation.png", dpi=110); plt.close(fig)

# 3. model comparison (validation mean over folds)
rows = list(csv.DictReader(open(ROOT / "research/experiments/summary_validation.csv")))
rows = [r for r in rows if r["exp_id"] in ids] or rows
fig, ax = plt.subplots(figsize=(10, 0.45 * len(rows) + 1.5))
y = range(len(rows))
ax.barh(list(y), [float(r["val_iou@0.5"]) for r in rows], xerr=[float(r["fold_range"]) / 2 for r in rows], color="#3b7dd8")
ax.set_yticks(list(y)); ax.set_yticklabels([r["exp_id"] for r in rows], fontsize=8); ax.invert_yaxis()
ax.set_xlabel("validation micro IoU @0.5 (mean over spatial folds; bar = half fold range)")
fig.tight_layout(); fig.savefig(FIG / "model_comparison_validation.png", dpi=110); plt.close(fig)
print("figures written to", FIG)
