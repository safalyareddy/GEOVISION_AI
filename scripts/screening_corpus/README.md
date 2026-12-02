# Screening-corpus construction (domain screener calibration)

The calibration corpus is **not committed**: it mixes project tiles with third-party images
(Sentinel-2 previews © Copernicus/ESA open data, NAIP previews via Microsoft Planetary Computer,
macOS stock account pictures, scikit-image / scikit-learn sample images). Rebuild it locally:

```bash
WORK=/path/to/scratch            # any empty working directory
python3 scripts/screening_corpus/fetch_sentinel2_thumbnails.py $WORK/corpus/pos_s2_thumbs   # ~4 MB, public STAC
python3 scripts/screening_corpus/fetch_naip_previews.py        $WORK/corpus/pos_naip        # ~6 MB
# macOS only: convert stock account pictures to PNG
mkdir -p $WORK/corpus/heic_png && for f in "/Library/User Pictures"/*/*.heic; do \
  c=$(basename "$(dirname "$f")"); n=$(basename "$f" .heic | tr ' ' '_'); \
  sips -s format png "$f" --out "$WORK/corpus/heic_png/${c}__${n}.png" >/dev/null; done
python scripts/screening_corpus/build_screening_corpus.py $WORK dataset
python scripts/calibrate_domain_screener.py $WORK/corpus/labelled            # add --write-probe to regenerate the probe
```

Split rule: calib vs eval is assigned by **source** (project scene R1 vs R2, Sentinel-2 AOI,
NAIP image, original photograph, generator seed), so crops or re-encodings of one source never
appear on both sides. Each fetch writes `_provenance.json` (STAC item IDs and URLs).
Upstream availability changes over time, so a rebuilt corpus may differ slightly from the one
recorded in `reports/input_validation/screener_calibration_results.json`.
