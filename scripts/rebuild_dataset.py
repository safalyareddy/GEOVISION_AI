#!/usr/bin/env python3
"""
Rebuild dataset/{train,val,test} from the public source scenes and verify every tile.

Source: Kaggle "tekbahadurkshetri/water-bodies-in-satellite-imagery" (CC BY-SA 4.0): two Sentinel-2
scenes (X_train.tif, X_test.tif) with masks rasterised from a Nepal river shapefile.

Tiles are the first three bands * 255 truncated to uint8, no-data (NaN) written as 0. Positions and SHA-256
hashes come from config/split_manifest.json. The script fails if any image or mask differs from the original.

  python scripts/rebuild_dataset.py                  # downloads the source (about 149 MB)
  python scripts/rebuild_dataset.py --zip a.zip      # uses a zip you already downloaded
"""
import argparse
import hashlib
import io
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

import cv2
import numpy as np
import tifffile

ROOT = Path(__file__).resolve().parent.parent
URL = "https://www.kaggle.com/api/v1/datasets/download/tekbahadurkshetri/water-bodies-in-satellite-imagery"
TILE = 256


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", type=Path, help="already downloaded Kaggle zip")
    ap.add_argument("--out", type=Path, default=ROOT / "dataset")
    args = ap.parse_args()

    records = json.loads((ROOT / "config/split_manifest.json").read_text())["tiles"]
    if args.zip:
        raw = args.zip.read_bytes()
    else:
        print(f"Downloading {URL}")
        with urllib.request.urlopen(URL) as resp:
            raw = resp.read()
    archive = zipfile.ZipFile(io.BytesIO(raw))
    scenes = {}
    for name in ("train", "test"):
        x = tifffile.imread(io.BytesIO(archive.read(f"X_{name}.tif")))[..., :3]
        y = np.squeeze(tifffile.imread(io.BytesIO(archive.read(f"y_{name}.tif"))))
        rgb = np.floor(np.nan_to_num(x) * 255).astype(np.uint8)
        scenes[name] = (rgb, (y > 0).astype(np.uint8) * 255)

    bad = 0
    for rec in records:
        rgb, mask = scenes["test" if rec["split"] == "test" else "train"]
        window = np.s_[rec["row"]:rec["row"] + TILE, rec["col"]:rec["col"] + TILE]
        img, msk = rgb[window], mask[window]
        for sub, arr, key in (("images", img[..., ::-1], "image_sha256"), ("masks", msk, "mask_sha256")):
            png = cv2.imencode(".png", np.ascontiguousarray(arr))[1].tobytes()
            bad += hashlib.sha256(png).hexdigest() != rec[key]
            path = args.out / rec["split"] / sub / f"{rec['stem']}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(png)
    print(f"Wrote {len(records)} image/mask pairs to {args.out}; hash mismatches: {bad} of {2 * len(records)} files")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
