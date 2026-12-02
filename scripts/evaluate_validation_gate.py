#!/usr/bin/env python3
"""
End-to-end confusion matrix of the full validation gate (decode -> screening -> georeferencing)
on a labelled corpus (see scripts/screening_corpus/README.md).

Positive = genuine satellite/aerial imagery (should be ACCEPTED: states A/B).
Negative = non-remote-sensing image (should be BLOCKED: states D/E).
State C (ambiguous, user confirmation required) is reported separately: it is neither an automatic
accept nor an automatic reject.

Usage: python scripts/evaluate_validation_gate.py <corpus_dir> [--out reports/input_validation/gate_confusion.json]
"""
import argparse, csv, json, sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.utils.input_validator import validate_satellite_input  # noqa: E402

OUTCOME = {"STATE_A_VERIFIED_GEOSPATIAL": "accept", "STATE_B_UNVERIFIED_GEOSPATIAL": "accept",
           "STATE_C_AMBIGUOUS_INPUT": "ambiguous", "STATE_D_NON_SATELLITE": "reject", "STATE_E_INVALID_IMAGE": "reject"}

ap = argparse.ArgumentParser(); ap.add_argument("corpus", type=Path)
ap.add_argument("--out", type=Path, default=ROOT / "reports/input_validation/gate_confusion.json")
a = ap.parse_args()
rows = list(csv.DictReader(open(a.corpus / "manifest.csv")))
items = []
for r in rows:
    res = validate_satellite_input(raw_bytes=(a.corpus / "images" / r["file"]).read_bytes(), filename=r["file"])
    items.append({**r, "state": res.state.value, "outcome": OUTCOME[res.state.value], "score": round(res.semantic_score, 4)})
summary = {}
for split in ["calib", "eval", "all"]:
    sel = [i for i in items if split == "all" or i["split"] == split]
    c = Counter((("satellite" if i["label"] == "1" else "non_satellite"), i["outcome"]) for i in sel)
    st = Counter((("satellite" if i["label"] == "1" else "non_satellite"), i["state"]) for i in sel)
    npos = sum(i["label"] == "1" for i in sel); nneg = len(sel) - npos
    summary[split] = {"n_satellite": npos, "n_non_satellite": nneg,
                      "outcomes": {f"{k[0]}->{k[1]}": v for k, v in sorted(c.items())},
                      "states": {f"{k[0]}->{k[1]}": v for k, v in sorted(st.items())},
                      "false_accept_rate": round(c[("non_satellite", "accept")] / max(nneg, 1), 4),
                      "false_reject_rate": round(c[("satellite", "reject")] / max(npos, 1), 4),
                      "satellite_needing_confirmation_rate": round(c[("satellite", "ambiguous")] / max(npos, 1), 4),
                      "non_satellite_needing_confirmation_rate": round(c[("non_satellite", "ambiguous")] / max(nneg, 1), 4)}
by_cat = defaultdict(Counter)
for i in items:
    by_cat[i["category"]][i["outcome"]] += 1
out = {"summary": summary, "by_category": {k: dict(v) for k, v in sorted(by_cat.items())},
       "errors": [i for i in items if (i["label"] == "1" and i["outcome"] != "accept") or (i["label"] == "0" and i["outcome"] != "reject")]}
a.out.parent.mkdir(parents=True, exist_ok=True); a.out.write_text(json.dumps(out, indent=1))
print(json.dumps(summary, indent=1))
