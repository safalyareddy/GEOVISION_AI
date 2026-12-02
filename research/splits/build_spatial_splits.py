#!/usr/bin/env python3
"""
Recover the true geometry of the train/val tiles and build leak-free spatial folds.

Finding (2026-10-21 audit, re-derived here): all 360 train+val tiles are 256x256 windows cut with a
128-pixel stride from ONE scene ("R1", 2048 x 3200 px), then randomly split; every validation tile's pixels
also occur in training tiles. The 54 test tiles are a separate, non-overlapping 6 x 9 grid ("R2").

Method: overlapping windows share pixel-identical 128x128 quadrants. Each quadrant with real texture
(not uniform / no-data) is hashed; two tiles sharing a quadrant hash have a known relative offset.
A BFS over these links assigns every tile a global (y, x) position. No thresholds or heuristics are involved
beyond excluding uniform quadrants.

Folds: R1 is cut into 4 vertical blocks on the 128-px lattice. In fold k, validation = windows lying fully
inside block k; training = windows whose footprint stays >= 128 px away from block k (buffer); other windows
are excluded for that fold. A greedy non-overlapping subset of the validation windows is marked for metric
computation, so no validation pixel is counted twice.

Usage: python research/splits/build_spatial_splits.py   (writes research/splits/r1_spatial_folds.csv + .json)
"""
import csv, hashlib, json, sys
from collections import defaultdict, deque
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
QUADS = [(0, 0), (0, 128), (128, 0), (128, 128)]
BLOCK_EDGES = [0, 768, 1536, 2432, 3200]
BUFFER = 128


def main():
    tiles = {}
    for split in ("train", "val", "test"):
        for p in sorted((ROOT / "dataset" / split / "images").glob("*.png")):
            tiles[f"{split}/{p.stem}"] = np.asarray(Image.open(p).convert("RGB"))
    r1 = [k for k in tiles if not k.startswith("test/")]

    owners = defaultdict(list)                      # quadrant hash -> [(tile, qy, qx)]
    for k in r1:
        a = tiles[k]
        for qy, qx in QUADS:
            q = a[qy:qy + 128, qx:qx + 128]
            if q.std() < 1.0:                       # uniform / no-data quadrants are not identifying
                continue
            owners[hashlib.sha1(q.tobytes()).hexdigest()].append((k, qy, qx))
    links = defaultdict(set)
    for occ in owners.values():
        if len(occ) > 4:                            # a real quadrant occurs in at most 4 windows
            continue
        for a_k, ay, ax in occ:
            for b_k, by, bx in occ:
                if a_k != b_k:
                    links[a_k].add((b_k, ay - by, ax - bx))   # pos(b) = pos(a) + (ay - by, ax - bx)

    pos, comps = {}, []
    for start in r1:
        if start in pos:
            continue
        pos[start] = (0, 0); comp = [start]; dq = deque([start])
        while dq:
            u = dq.popleft()
            for v, dy, dx in links[u]:
                p = (pos[u][0] + dy, pos[u][1] + dx)
                if v not in pos:
                    pos[v] = p; comp.append(v); dq.append(v)
                elif pos[v] != p:
                    raise SystemExit(f"inconsistent placement for {v}")
        comps.append(comp)
    main_comp = max(comps, key=len)
    y0 = min(pos[k][0] for k in main_comp); x0 = min(pos[k][1] for k in main_comp)
    placed = {k: (pos[k][0] - y0, pos[k][1] - x0) for k in main_comp}
    H = max(y for y, _ in placed.values()) + 256; W = max(x for _, x in placed.values()) + 256
    unplaced = sorted(set(r1) - set(placed))

    rows = []
    for f in range(len(BLOCK_EDGES) - 1):
        a, b = BLOCK_EDGES[f], BLOCK_EDGES[f + 1]
        roles = {}
        for k, (y, x) in placed.items():
            if a <= x and x + 256 <= b:
                roles[k] = "val"
            elif x + 256 <= a - BUFFER or x >= b + BUFFER:
                roles[k] = "train"
            else:
                roles[k] = "excluded_buffer"
        taken = []
        for k in sorted([k for k, r in roles.items() if r == "val"], key=lambda k: placed[k]):
            y, x = placed[k]
            if all(abs(y - ty) >= 256 or abs(x - tx) >= 256 for ty, tx in taken):
                taken.append((y, x)); roles[k] = "val_metric"
        for k in r1:
            gy, gx = placed.get(k, ("", ""))
            rows.append({"fold": f, "tile": k, "original_split": k.split("/")[0], "global_y": gy, "global_x": gx,
                         "role": roles.get(k, "excluded_unplaced")})
    with open(OUT / "r1_spatial_folds.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    summary = {"scene_R1_extent_px": [H, W], "placed": len(placed), "unplaced": unplaced, "components": [len(c) for c in comps],
               "block_edges_x": BLOCK_EDGES, "buffer_px": BUFFER, "folds": {}}
    for f in range(len(BLOCK_EDGES) - 1):
        fr = [r for r in rows if r["fold"] == f]
        def wf(role):
            ks = [r["tile"] for r in fr if r["role"] in role]
            return len(ks), round(100 * float(np.mean([(np.asarray(Image.open(ROOT / 'dataset' / k.split('/')[0] / 'masks' / (k.split('/')[1] + '.png')).convert('L')) >= 128).mean() for k in ks])), 2) if ks else None
        summary["folds"][f] = {"train": wf(("train",)), "val_all": wf(("val", "val_metric")), "val_metric": wf(("val_metric",)),
                               "excluded": sum(r["role"].startswith("excluded") for r in fr)}
    (OUT / "r1_spatial_folds.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
