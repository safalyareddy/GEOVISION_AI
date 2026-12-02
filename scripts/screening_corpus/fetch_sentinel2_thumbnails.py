"""Fetch Sentinel-2 L2A preview thumbnails (public Earth Search STAC) from diverse regions for validator calibration."""
import json, sys, urllib.request, random
from pathlib import Path
out = Path(sys.argv[1]); random.seed(7)
API = "https://earth-search.aws.element84.com/v1/search"
# (name, bbox) spanning climates / water types; two dates each
AOIS = [("amazon",[-60.2,-3.3,-59.8,-2.9]),("nile_delta",[31.0,30.8,31.4,31.2]),("sahara",[10.0,25.0,10.4,25.4]),("netherlands",[4.6,52.2,5.0,52.6]),
 ("ganges",[88.2,22.0,88.6,22.4]),("lake_victoria",[32.6,-0.4,33.0,0.0]),("siberia",[105.0,62.0,105.4,62.4]),("alps",[7.8,45.9,8.2,46.3]),
 ("mississippi",[-90.2,29.8,-89.8,30.2]),("great_lakes",[-83.2,42.2,-82.8,42.6]),("australia_outback",[133.8,-23.9,134.2,-23.5]),("patagonia",[-72.4,-50.6,-72.0,-50.2]),
 ("iceland",[-21.2,64.0,-20.8,64.4]),("bangladesh",[90.2,23.6,90.6,24.0]),("tokyo",[139.6,35.6,140.0,36.0]),("california_valley",[-121.6,37.0,-121.2,37.4]),
 ("india_reservoir",[76.0,15.2,76.4,15.6]),("canada_lakes",[-100.4,56.6,-100.0,57.0]),("namibia_coast",[14.4,-22.9,14.8,-22.5]),("indonesia",[110.2,-7.8,110.6,-7.4]),
 ("kazakhstan",[66.6,46.4,67.0,46.8]),("spain_farmland",[-5.2,37.4,-4.8,37.8]),("brazil_reservoir",[-47.6,-21.4,-47.2,-21.0]),("himalaya",[85.2,27.6,85.6,28.0]),
 ("china_karst",[110.2,24.6,110.6,25.0]),("egypt_city",[31.1,29.9,31.5,30.3]),("finland",[25.4,61.2,25.8,61.6]),("congo",[15.2,-4.4,15.6,-4.0]),
 ("arizona",[-111.8,33.2,-111.4,33.6]),("vietnam_mekong",[105.6,10.0,106.0,10.4])]
DATES = ["2023-03-01T00:00:00Z/2023-04-30T23:59:59Z", "2023-08-01T00:00:00Z/2023-09-30T23:59:59Z"]
log = []
for name, bbox in AOIS:
    for d in DATES:
        body = json.dumps({"collections": ["sentinel-2-l2a"], "bbox": bbox, "datetime": d, "limit": 5,
                           "query": {"eo:cloud_cover": {"lt": 25}}}).encode()
        try:
            req = urllib.request.Request(API, data=body, headers={"Content-Type": "application/json"})
            feats = json.load(urllib.request.urlopen(req, timeout=30)).get("features", [])
            if not feats: continue
            f = feats[0]; url = f["assets"].get("thumbnail", {}).get("href")
            if not url: continue
            fn = out / f"s2_{name}_{f['properties']['datetime'][:10]}.jpg"
            data = urllib.request.urlopen(url, timeout=30).read(); fn.write_bytes(data)
            log.append({"file": fn.name, "item": f["id"], "cloud": f["properties"].get("eo:cloud_cover"), "url": url, "bytes": len(data)})
        except Exception as e:
            log.append({"aoi": name, "date": d, "error": str(e)[:200]})
json.dump(log, open(out/"_provenance.json", "w"), indent=1)
print(sum("file" in l for l in log), "thumbnails;", sum("error" in l for l in log), "errors")
