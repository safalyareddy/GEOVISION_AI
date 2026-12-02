#!/usr/bin/env python3
"""
Fit and evaluate the satellite-domain screening probe (src/utils/domain_screener.py).

Input: a corpus directory with manifest.csv (file,label,category,source_group,split) and images/.
The corpus is built by scripts/build_screening_corpus.py; it is not committed because it contains
third-party images (see reports/input_validation/SCREENER_CALIBRATION.md for provenance).

Protocol (fixed before the held-out split is scored):
1. Every image goes through the production decoder (decode_upload) and the production feature
   extractor (domain_screener.extract_features), exactly as an upload would.
2. Logistic regression (C=1.0, balanced class weights) is fitted on split == "calib" only.
3. Thresholds come from calib scores only:
     accept = max(0.50, max calib negative score + 0.05)
     reject = max(0.01, min(0.25, min calib positive score - 0.05))
4. The held-out split == "eval" is scored once with the frozen probe and thresholds.

Usage:
  python scripts/calibrate_domain_screener.py <corpus_dir> [--write-probe]
"""
import argparse
import csv
import json
import sys
from collections import Counter
from datetime import date
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.utils import domain_screener as ds  # noqa: E402
from src.utils.image_decoding import decode_upload, DecodeError  # noqa: E402
from src.utils.artifacts import resolve  # noqa: E402


def _features(session, rgbs):
    """Production feature path (same preprocessing and graph as domain_screener), without the self-check,
    because this script is what records the self-check reference scores."""
    return session.run(None, {"image": np.stack([ds.preprocess(a) for a in rgbs]).astype(np.float32)})[0].astype(np.float64)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("corpus", type=Path)
    ap.add_argument("--write-probe", action="store_true", help="write src/utils/assets/domain_probe_v1.json")
    ap.add_argument("--out", type=Path, default=ROOT / "reports/input_validation/screener_calibration_results.json")
    args = ap.parse_args()

    from sklearn.linear_model import LogisticRegression

    rows = list(csv.DictReader(open(args.corpus / "manifest.csv")))
    rgbs, keep, decode_fail = [], [], []
    for r in rows:
        try:
            rgbs.append(decode_upload((args.corpus / "images" / r["file"]).read_bytes()).rgb)
            keep.append(r)
        except DecodeError as e:
            decode_fail.append((r["file"], str(e)))
    import onnxruntime as ort
    session = ort.InferenceSession(str(resolve("domain_screener")), providers=["CPUExecutionProvider"])
    feats = np.concatenate([_features(session, rgbs[i:i + 16]) for i in range(0, len(rgbs), 16)])
    y = np.array([int(r["label"]) for r in keep])
    split = np.array([r["split"] for r in keep])
    cal, ev = split == "calib", split == "eval"

    clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000).fit(feats[cal], y[cal])
    score = clf.predict_proba(feats)[:, 1]
    t_acc = float(max(0.50, score[cal & (y == 0)].max() + 0.05))
    t_rej = float(max(0.01, min(0.25, score[cal & (y == 1)].min() - 0.05)))

    def outcome(s):
        return "accept" if s >= t_acc else ("reject" if s < t_rej else "ambiguous")

    def table(mask):
        c = Counter((("satellite" if y[i] else "non_satellite"), outcome(score[i])) for i in np.where(mask)[0])
        pos, neg = int((mask & (y == 1)).sum()), int((mask & (y == 0)).sum())
        return {
            "n_positive": pos, "n_negative": neg,
            "confusion": {f"{k[0]}->{k[1]}": v for k, v in sorted(c.items())},
            "false_accept_rate": round(c[("non_satellite", "accept")] / max(neg, 1), 4),
            "false_reject_rate": round(c[("satellite", "reject")] / max(pos, 1), 4),
            "positive_to_ambiguous_rate": round(c[("satellite", "ambiguous")] / max(pos, 1), 4),
            "negative_to_ambiguous_rate": round(c[("non_satellite", "ambiguous")] / max(neg, 1), 4),
        }

    per_item = [{"file": r["file"], "label": int(r["label"]), "category": r["category"], "split": r["split"],
                 "score": round(float(s), 4), "outcome": outcome(s)} for r, s in zip(keep, score)]
    results = {
        "probe_version": "domain_probe_v1",
        "date": str(date.today()),
        "encoder": {"repo": ds.ENCODER_REPO, "revision": ds.ENCODER_REVISION, "sha256": ds.ENCODER_SHA256},
        "thresholds": {"accept": t_acc, "reject": t_rej,
                       "rule": "accept=max(0.5, max calib neg + 0.05); reject=max(0.01, min(0.25, min calib pos - 0.05))"},
        "calib": table(cal), "eval_held_out": table(ev),
        "eval_by_category": {cat: dict(Counter(p["outcome"] for p in per_item if p["split"] == "eval" and p["category"] == cat))
                             for cat in sorted({p["category"] for p in per_item if p["split"] == "eval"})},
        "eval_errors": [p for p in per_item if p["split"] == "eval" and
                        ((p["label"] == 1 and p["outcome"] != "accept") or (p["label"] == 0 and p["outcome"] != "reject"))],
        "decode_failures": decode_fail,
        "per_item": per_item,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=1))
    print(json.dumps({k: results[k] for k in ("thresholds", "calib", "eval_held_out")}, indent=1))
    print("eval errors:", [(e["file"], e["score"], e["outcome"]) for e in results["eval_errors"]])

    if args.write_probe:
        from src.utils.artifacts import sha256_file
        ds_sha = sha256_file(resolve("domain_screener"))
        probe = {
            "version": "domain_probe_v1",
            "created": str(date.today()),
            "features": "L2-normalised concat[mean(C5), std(C5), mean(C4)] of ImageNet ResNet34 (int8 ONNX graph), "
                        "input: shorter side 224 bicubic, centre crop 224, ImageNet mean/std",
            "encoder": results["encoder"],
            "coef": [float(v) for v in clf.coef_[0]],
            "intercept": float(clf.intercept_[0]),
            "screener_artifact": {"file": resolve("domain_screener").name, "sha256": ds_sha},
            "self_check": {name: float(clf.predict_proba(_features(session, [img]))[0, 1])
                           for name, img in ds.reference_images().items()},
            "threshold_accept": t_acc,
            "threshold_reject": t_rej,
            "calibration_summary": {"calib": results["calib"], "eval_held_out": results["eval_held_out"]},
        }
        ds.PROBE_PATH.parent.mkdir(parents=True, exist_ok=True)
        ds.PROBE_PATH.write_text(json.dumps(probe))
        print("wrote", ds.PROBE_PATH)


if __name__ == "__main__":
    main()
