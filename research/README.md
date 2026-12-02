# GeoVision AI — research pipeline (development only)

Nothing in `research/` is imported by the production app. Install the development stack:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt
```

## 1. Leak-free spatial folds

```bash
python research/splits/build_spatial_splits.py      # -> research/splits/r1_spatial_folds.csv / .json
```

All 360 original train+val tiles are 50 %-overlapping windows of one scene (R1). The script recovers each tile's
exact position from pixel-identical 128×128 quadrants and cuts R1 into 4 vertical blocks with a 128-px buffer.
Validation uses 24 non-overlapping tiles per block. The 54 test tiles (scene R2) are never used for selection.

## 2. Experiments

```bash
python research/train.py --config research/configs/E00_baseline_fpn_focaltversky.json --fold 3
research/run_queue.sh "3 0" research/configs/E01_loss_bce_dice.json research/configs/E13_arch_unet.json
python research/summarize.py --folds 3,0          # per-fold + mean/std + delta vs E00 -> research/experiments/results_*.csv/json
python research/size_boundary_analysis.py --val E00_baseline_fpn_focaltversky E14_arch_unetpp
python research/error_analysis.py --run research/experiments/E00_baseline_fpn_focaltversky/fold3
python research/make_plots.py E00_baseline_fpn_focaltversky E13_arch_unet E14_arch_unetpp
```

**Each run writes `research/experiments/<id>/fold<k>/`:**
- `config.json`
- `history.csv`: per-epoch losses, validation IoU, Dice, precision and recall
- `summary.json`: best epoch, metrics at τ 0.5 and at the validation-best τ, and the full threshold sweep
- `val_probs.npz`: not committed

Each run also appends a line to `research/experiments/registry.jsonl`, including failed runs. Seeds are fixed
(default 42). MPS kernels are not bit-deterministic, so repeated runs differ slightly; E09 measures this effect.

## 3. Final fit, test evaluation and ONNX export (only for a selected configuration)

```bash
python research/train.py --config <cfg with "frozen_threshold"> --fold all --epochs <median best epoch> --save-checkpoint --evaluate-test
python research/export_candidate.py research/checkpoints/<exp>_foldall.pth --threshold <frozen tau>
```

Results and their interpretation: `research/reports/02_RESEARCH_RESULTS.md`; audit: `research/reports/01_AUDIT.md`.
