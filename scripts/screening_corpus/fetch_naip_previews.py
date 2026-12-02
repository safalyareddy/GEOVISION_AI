import json, sys, urllib.request
from pathlib import Path
out = Path(sys.argv[1]); log = []
API = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
pts = [(-122.27,37.80),(-90.07,29.95),(-104.99,39.74),(-87.63,41.88),(-80.19,25.76),(-112.07,33.45),(-95.37,29.76),(-71.06,42.36),(-93.27,44.98),(-118.24,34.05),
       (-84.39,33.75),(-122.68,45.52),(-97.74,30.27),(-86.78,36.16),(-81.69,41.50),(-76.61,39.29),(-115.14,36.17),(-89.40,43.07),(-120.74,47.75),(-83.05,42.33)]
for lon, lat in pts:
    body = json.dumps({"collections": ["naip"], "intersects": {"type": "Point", "coordinates": [lon, lat]}, "limit": 1}).encode()
    try:
        f = json.load(urllib.request.urlopen(urllib.request.Request(API, data=body, headers={"Content-Type": "application/json"}), timeout=30))["features"][0]
        url = f["assets"]["rendered_preview"]["href"]
        data = urllib.request.urlopen(url, timeout=60).read()
        fn = out / f"naip_{f['id']}.png"; fn.write_bytes(data); log.append({"file": fn.name, "item": f["id"], "url": url, "bytes": len(data)})
    except Exception as e:
        log.append({"pt": [lon, lat], "error": str(e)[:200]})
json.dump(log, open(out/"_provenance.json", "w"), indent=1); print(sum("file" in l for l in log), "ok", sum("error" in l for l in log), "errors")
