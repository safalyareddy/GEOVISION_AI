"""Build the labelled screening corpus (positives = genuine satellite/aerial; negatives = non-remote-sensing).
Writes images to <out>/images and a manifest CSV with label, category, source group and calib/eval split.
Split rule: by SOURCE (scene / AOI / original photo / generator seed), never by crop, so near-copies never straddle."""
import sys, io, csv, json, random, hashlib
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
SP = Path(sys.argv[1]); DS = Path(sys.argv[2]); OUT = SP/"corpus/labelled"; IM = OUT/"images"; IM.mkdir(parents=True, exist_ok=True)
rows = []; rng = np.random.default_rng(42); random.seed(42)
def save(img, name, label, cat, group, split, fmt="PNG", **kw):
    p = IM/name; img.save(p, format=fmt, **kw); rows.append(dict(file=name, label=label, category=cat, source_group=group, split=split))
# ---- POSITIVES ----
# project dataset: R1 (train/val scene) -> calib, R2 (test scene) -> eval. Subsample to keep balance.
r1 = sorted((DS/"train/images").glob("*.png"))[::6] + sorted((DS/"val/images").glob("*.png"))[::6]
r2 = sorted((DS/"test/images").glob("*.png"))[::2]
for p in r1: save(Image.open(p).convert("RGB"), f"pos_projR1_{p.parent.parent.name}_{p.stem}.png", 1, "sentinel2_project_tile", "projR1", "calib")
for p in r2: save(Image.open(p).convert("RGB"), f"pos_projR2_{p.stem}.png", 1, "sentinel2_project_tile", "projR2", "eval")
# Sentinel-2 L2A thumbnails: split by AOI (alternate AOIs)
thumbs = sorted((SP/"corpus/pos_s2_thumbs").glob("*.jpg")); aois = sorted({t.stem.rsplit("_", 1)[0] for t in thumbs})
aoi_split = {a: ("calib" if i % 2 == 0 else "eval") for i, a in enumerate(aois)}
def best_crop(a, size):
    H, W, _ = a.shape; best = None
    for y in range(0, H-size+1, 16):
        for x in range(0, W-size+1, 16):
            c = a[y:y+size, x:x+size]; nd = ((c.min(-1) > 245) | (c.max(-1) < 8)).mean()
            if best is None or nd < best[0]: best = (nd, c)
    return best
for t in thumbs:
    a = np.array(Image.open(t).convert("RGB")); aoi = t.stem.rsplit("_", 1)[0]; sp = aoi_split[aoi]
    save(Image.fromarray(a), f"pos_s2thumb_full_{t.stem}.jpg", 1, "sentinel2_thumbnail_with_nodata", f"s2:{aoi}", sp, fmt="JPEG", quality=92)
    nd, c = best_crop(a, 192)
    if nd < 0.05: save(Image.fromarray(c).resize((256, 256), Image.BILINEAR), f"pos_s2thumb_crop_{t.stem}.png", 1, "sentinel2_thumbnail_crop", f"s2:{aoi}", sp)
# NAIP aerial: several crops per image; first two images calib, third eval
naips = sorted((SP/"corpus/pos_naip").glob("*.png"))
for i, n in enumerate(naips):
    a = np.array(Image.open(n).convert("RGB")); H, W, _ = a.shape
    for j in range(6):
        y, x = rng.integers(0, H-512), rng.integers(0, W-512); c = a[y:y+512, x:x+512]
        if ((c.min(-1) > 245) | (c.max(-1) < 8)).mean() > 0.05: continue
        save(Image.fromarray(c), f"pos_naip{i}_crop{j}.png", 1, "naip_aerial_crop", f"naip:{n.stem}", "calib" if i < 2 else "eval")
# ---- NEGATIVES ----
def whatsapp(img):  # simulate messenger re-encoding: strip EXIF, resize long side to 1280 (or keep), JPEG q=70
    img = img.convert("RGB"); s = 1280/max(img.size)
    if s < 1: img = img.resize((int(img.width*s), int(img.height*s)), Image.BILINEAR)
    b = io.BytesIO(); img.save(b, "JPEG", quality=70); return Image.open(io.BytesIO(b.getvalue()))
heics = sorted((SP/"corpus/heic_png").glob("*.png"))
for i, h in enumerate(heics):
    cat, name = h.stem.split("__"); sp = "calib" if i % 2 == 0 else "eval"
    img = Image.open(h).convert("RGB")
    lab_cat = {"Flowers": "photo_flower", "Animals": "photo_animal", "Sports": "photo_object", "Instruments": "photo_object", "Fun": "photo_object_or_graphic", "Nature": "photo_nature"}[cat]
    if name == "Earth": lab_cat = "hard_negative_earth_globe_from_space"
    save(img, f"neg_macos_{cat}_{name}.png", 0, lab_cat, f"macos:{name}", sp)
    save(whatsapp(img), f"neg_whatsapp_macos_{cat}_{name}.jpg", 0, "whatsapp_simulated_" + lab_cat, f"macos:{name}", sp, fmt="JPEG", quality=95)
import skimage.data as skd
from sklearn.datasets import load_sample_images
sk = {"astronaut": "photo_portrait", "chelsea": "photo_animal", "coffee": "photo_object", "rocket": "photo_object", "horse": "graphic_silhouette",
      "camera": "photo_portrait_gray", "coins": "photo_object_gray", "page": "document_scan", "text": "document_text_photo", "logo": "logo",
      "brick": "texture_ground_level", "grass": "hard_negative_texture_grass", "gravel": "hard_negative_texture_gravel", "colorwheel": "graphic_gradient",
      "checkerboard": "graphic_pattern", "clock": "photo_object_gray", "immunohistochemistry": "hard_negative_microscopy", "hubble_deep_field": "hard_negative_astronomy",
      "moon": "hard_negative_lunar_surface_gray", "retina": "hard_negative_medical"}
for i, (n, cat) in enumerate(sorted(sk.items())):
    try: a = getattr(skd, n)()
    except Exception as e: print("skip", n, e); continue
    a = np.asarray(a).astype(np.float64) if np.asarray(a).dtype == bool else np.asarray(a)
    if a.dtype != np.uint8: a = (255*(a-a.min())/(np.ptp(a)+1e-9)).astype(np.uint8)
    img = Image.fromarray(a); save(img.convert("RGB") if img.mode not in ("RGB", "L") else img, f"neg_skimage_{n}.png", 0, cat, f"skimage:{n}", "calib" if i % 2 == 0 else "eval")
for i, (p, img) in enumerate(zip(load_sample_images().filenames, load_sample_images().images)):
    nm = Path(p).stem; save(Image.fromarray(img), f"neg_sklearn_{nm}.jpg", 0, "photo_flower" if nm == "flower" else "photo_architecture", f"sklearn:{nm}", "eval" if nm == "flower" else "calib", fmt="JPEG", quality=92)
    save(whatsapp(Image.fromarray(img)), f"neg_whatsapp_sklearn_{nm}.jpg", 0, "whatsapp_simulated_photo", f"sklearn:{nm}", "eval" if nm == "flower" else "calib", fmt="JPEG", quality=95)
# Synthetic: logos, documents, UI screenshots, charts, noise, gradients, solid; seeds split calib/eval
try: font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 28); small = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 14)
except Exception: font = small = ImageFont.load_default()
WORDS = "water flower shop open daily fresh bouquets quarterly report revenue analysis project status settings login dashboard".split()
def logo(seed):
    r = random.Random(seed); bg = tuple(r.randint(200, 255) for _ in range(3)); im = Image.new("RGB", (512, 512), bg); d = ImageDraw.Draw(im)
    for _ in range(r.randint(1, 4)):
        c = tuple(r.randint(0, 255) for _ in range(3)); x0, y0 = r.randint(40, 250), r.randint(40, 250); x1, y1 = x0+r.randint(80, 220), y0+r.randint(80, 220)
        (d.ellipse if r.random() < .5 else d.rectangle)([x0, y0, x1, y1], fill=c)
    d.text((60, 420), " ".join(r.sample(WORDS, 2)).upper(), fill=(20, 20, 20), font=font); return im
def document(seed):
    r = random.Random(seed); im = Image.new("RGB", (612, 792), (255, 255, 255)); d = ImageDraw.Draw(im); y = 40
    d.text((50, y), " ".join(r.sample(WORDS, 3)).title(), fill=(0, 0, 0), font=font); y += 50
    while y < 740: d.text((50, y), " ".join(r.choice(WORDS) for _ in range(9)), fill=(30, 30, 30), font=small); y += 20
    return im
def screenshot(seed):
    r = random.Random(seed); im = Image.new("RGB", (1280, 800), (245, 246, 248)); d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 1280, 40], fill=(50, 54, 62)); d.rectangle([0, 40, 220, 800], fill=(230, 232, 236))
    for k in range(8): d.text((20, 60+k*36), r.choice(WORDS).title(), fill=(40, 40, 40), font=small)
    for k in range(r.randint(3, 6)):
        x, y = 260+(k % 3)*330, 80+(k//3)*240; d.rectangle([x, y, x+300, y+200], fill=(255, 255, 255), outline=(200, 200, 205))
        d.text((x+12, y+12), " ".join(r.sample(WORDS, 2)).title(), fill=(20, 20, 20), font=small)
        d.rectangle([x+12, y+60, x+12+r.randint(60, 270), y+80], fill=tuple(r.randint(40, 200) for _ in range(3)))
    return im
def chart(seed):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    r = np.random.default_rng(seed); fig, ax = plt.subplots(figsize=(6, 4), dpi=100)
    (ax.bar if seed % 2 else ax.plot)(np.arange(12), r.random(12).cumsum()); ax.set_title("Quarterly " + WORDS[seed % len(WORDS)])
    b = io.BytesIO(); fig.savefig(b, format="png"); plt.close(fig); return Image.open(io.BytesIO(b.getvalue())).convert("RGB")
gens = {"logo": logo, "document_synthetic": document, "ui_screenshot_synthetic": screenshot, "chart_synthetic": chart}
for cat, fn in gens.items():
    for s in range(8):
        save(fn(s), f"neg_{cat}_{s}.png", 0, cat, f"gen:{cat}:{s}", "calib" if s < 4 else "eval")
for s in range(6):
    r = np.random.default_rng(100+s); sp = "calib" if s < 3 else "eval"
    save(Image.fromarray(r.integers(0, 256, (256, 256, 3), dtype=np.uint8)), f"neg_noise_uniform_{s}.png", 0, "noise_uniform", f"gen:noise_u:{s}", sp)
    save(Image.fromarray(np.clip(r.normal(128, 40, (256, 256, 3)), 0, 255).astype(np.uint8)), f"neg_noise_gauss_{s}.png", 0, "noise_gaussian", f"gen:noise_g:{s}", sp)
    g = np.linspace(0, 255, 256)[None, :, None] * np.array([r.random(), r.random(), r.random()])[None, None]
    save(Image.fromarray(np.repeat(g, 256, 0).astype(np.uint8)), f"neg_gradient_{s}.png", 0, "graphic_gradient", f"gen:grad:{s}", sp)
    save(Image.new("RGB", (256, 256), tuple(int(v) for v in r.integers(0, 256, 3))), f"neg_solid_{s}.png", 0, "solid_color", f"gen:solid:{s}", sp)
with open(OUT/"manifest.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
import collections
print(len(rows), "images"); print(collections.Counter((r["label"], r["split"]) for r in rows))
print(collections.Counter(r["category"] for r in rows))
