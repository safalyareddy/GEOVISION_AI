"""
GeoVision AI — GeoTIFF georeferencing parser and pixel-area model.

Reads the GeoTIFF tags (ModelPixelScale 33550, ModelTiepoint 33922, ModelTransformation 34264,
GeoKeyDirectory 34735) with tifffile and decides whether a physically meaningful pixel area can be
derived. The policy is conservative: georeferencing is only "verified" when the coordinate system
type and its units are known. Anything else is reported as present-but-unusable, never as metres
by assumption.

Supported:
- Projected CRS with explicit linear units (ProjLinearUnitsGeoKey: metre, foot, US survey foot).
- Projected CRS without a units key whose EPSG code is in a known-metre family (UTM zones on
  WGS 84 / ETRS89 / NAD83), or EPSG:3857 Web Mercator, for which the nominal metres are
  corrected by the Mercator scale factor at each row's latitude.
- Geographic CRS (degrees): per-row cell area on a sphere of authalic radius 6371007.2 m
  (deviation from the WGS 84 ellipsoid is below about 0.5 %).

Not supported (reported as unverifiable): other projected EPSG codes without a units key,
geocentric models, rotated/sheared transforms in geographic CRSs, and implausible pixel sizes.
"""

from __future__ import annotations

import io
import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional

import numpy as np

AUTHALIC_RADIUS_M = 6371007.2
WEB_MERCATOR_RADIUS_M = 6378137.0

_UNIT_TO_METRE = {9001: 1.0, 9002: 0.3048, 9003: 1200.0 / 3937.0}
_UNIT_NAMES = {9001: "metre", 9002: "foot", 9003: "US survey foot"}


class GeoStatus(str, Enum):
    VERIFIED = "VERIFIED"                    # usable CRS + transform + known units
    UNVERIFIABLE = "UNVERIFIABLE"            # tags present but area cannot be derived defensibly
    INVALID = "INVALID"                      # tags present but malformed / non-physical
    ABSENT = "ABSENT"                        # not a GeoTIFF / no georeferencing tags


@dataclass
class GeoReference:
    status: GeoStatus
    reason: str
    model_type: Optional[str] = None         # "projected" / "geographic"
    epsg: Optional[int] = None
    crs_description: Optional[str] = None
    linear_unit: Optional[str] = None
    pixel_size: Optional[tuple] = None       # (x, y) in CRS units, absolute
    origin: Optional[tuple] = None           # (x, y) of the upper-left corner in CRS units
    transform_kind: Optional[str] = None     # "scale+tiepoint" / "affine"
    affine: Optional[tuple] = None           # (a, b, c, d, e, f): x = a*col + b*row + c ; y = d*col + e*row + f
    nominal_pixel_size_m: Optional[tuple] = None
    raw_keys: Dict[str, object] = field(default_factory=dict)

    @property
    def is_verified(self) -> bool:
        return self.status == GeoStatus.VERIFIED

    def pixel_area_m2_by_row(self, height: int, width: int) -> np.ndarray:
        """Ground area (m^2) of one pixel in each image row, for an image of the given size."""
        if not self.is_verified:
            raise ValueError("Pixel area is only defined for verified georeferencing.")
        a, b, c, d, e, f = self.affine
        rows = np.arange(height, dtype=np.float64)
        if self.model_type == "projected":
            unit = _UNIT_TO_METRE[_unit_code(self.linear_unit)]
            base = abs(a * e - b * d) * unit * unit
            if self.epsg == 3857:
                # Web Mercator nominal metres: ground area = nominal area * cos^2(latitude)
                y_centre = f + e * (rows + 0.5) + d * (width / 2.0)
                lat = 2.0 * np.arctan(np.exp(y_centre / WEB_MERCATOR_RADIUS_M)) - math.pi / 2.0
                return base * np.cos(lat) ** 2
            return np.full(height, base)
        # geographic: x = lon (deg), y = lat (deg); requires axis-aligned transform (checked at parse)
        lat_top = np.radians(f + e * rows)
        lat_bot = np.radians(f + e * (rows + 1.0))
        dlon = math.radians(abs(a))
        return AUTHALIC_RADIUS_M ** 2 * dlon * np.abs(np.sin(lat_top) - np.sin(lat_bot))

    def area_km2(self, mask: np.ndarray) -> float:
        """Area of True pixels in a mask that has the georeferenced image's full resolution."""
        h, w = mask.shape
        per_row = self.pixel_area_m2_by_row(h, w)
        return float((mask.sum(axis=1).astype(np.float64) * per_row).sum() / 1e6)


def _unit_code(name: Optional[str]) -> int:
    for k, v in _UNIT_NAMES.items():
        if v == name:
            return k
    raise ValueError(f"Unsupported linear unit {name!r}")


def _metre_family(epsg: int) -> bool:
    return (32601 <= epsg <= 32660 or 32701 <= epsg <= 32760      # WGS 84 / UTM
            or 25828 <= epsg <= 25838                              # ETRS89 / UTM
            or 26901 <= epsg <= 26923                              # NAD83 / UTM
            or epsg == 3857)


def _describe(epsg: Optional[int], model_type: str) -> str:
    if epsg is None:
        return f"{model_type} CRS (no EPSG code)"
    if 32601 <= epsg <= 32660:
        return f"EPSG:{epsg} (WGS 84 / UTM zone {epsg - 32600}N)"
    if 32701 <= epsg <= 32760:
        return f"EPSG:{epsg} (WGS 84 / UTM zone {epsg - 32700}S)"
    if epsg == 4326:
        return "EPSG:4326 (WGS 84 geographic)"
    if epsg == 3857:
        return "EPSG:3857 (WGS 84 / Pseudo-Mercator)"
    return f"EPSG:{epsg} ({model_type})"


def parse_georeference(raw: bytes) -> GeoReference:
    """Parse GeoTIFF georeferencing from raw TIFF bytes. Never raises for malformed tags."""
    if raw[:4] not in (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+"):
        return GeoReference(GeoStatus.ABSENT, "Not a TIFF file: no embedded georeferencing.")
    try:
        import tifffile
        with tifffile.TiffFile(io.BytesIO(raw)) as tf:
            page = tf.pages[0]
            tags = {t.code: t.value for t in page.tags.values()}
            height, width = int(page.imagelength), int(page.imagewidth)
            geo = page.geotiff_tags if 34735 in tags else None
    except Exception as e:
        return GeoReference(GeoStatus.INVALID, f"GeoTIFF tags could not be read: {type(e).__name__}: {e}")

    has_any = any(c in tags for c in (33550, 33922, 34264, 34735))
    if not has_any:
        return GeoReference(GeoStatus.ABSENT, "TIFF without GeoTIFF georeferencing tags.")
    if not geo:
        return GeoReference(GeoStatus.UNVERIFIABLE, "Georeferencing transform present but the GeoKeyDirectory (CRS) is missing.")

    keys = {k: v for k, v in geo.items() if k.endswith("GeoKey")}
    model_raw = keys.get("GTModelTypeGeoKey")
    model_code = int(getattr(model_raw, "value", model_raw)) if model_raw is not None else None
    model_type = {1: "projected", 2: "geographic", 3: "geocentric"}.get(model_code)
    ref = GeoReference(GeoStatus.UNVERIFIABLE, "", model_type=model_type, raw_keys={k: str(v) for k, v in keys.items()})

    if model_type not in ("projected", "geographic"):
        ref.reason = f"Unsupported or missing GeoTIFF model type ({model_raw!r})."
        return ref

    # --- transform ---
    try:
        if 34264 in tags:
            m = [float(v) for v in tags[34264]]
            if len(m) < 16:
                raise ValueError("ModelTransformation must have 16 values")
            a, b, c, d, e, f = m[0], m[1], m[3], m[4], m[5], m[7]
            ref.transform_kind = "affine"
        elif 33550 in tags and 33922 in tags:
            sx, sy = float(tags[33550][0]), float(tags[33550][1])
            tp = [float(v) for v in tags[33922]]
            i, j, x, y = tp[0], tp[1], tp[3], tp[4]
            a, b, d, e = sx, 0.0, 0.0, -sy
            c, f = x - i * sx, y + j * sy
            ref.transform_kind = "scale+tiepoint"
        else:
            ref.status, ref.reason = GeoStatus.UNVERIFIABLE, "GeoTIFF lacks a pixel-scale/tiepoint pair or a transformation matrix."
            return ref
    except Exception as ex:
        ref.status, ref.reason = GeoStatus.INVALID, f"Malformed georeferencing transform: {ex}"
        return ref
    vals = (a, b, c, d, e, f)
    if not all(math.isfinite(v) for v in vals) or abs(a * e - b * d) <= 0:
        ref.status, ref.reason = GeoStatus.INVALID, "Degenerate or non-finite georeferencing transform."
        return ref
    ref.affine, ref.origin = vals, (c, f)
    ref.pixel_size = (math.hypot(a, d), math.hypot(b, e))

    # --- CRS + units ---
    if model_type == "projected":
        code = keys.get("ProjectedCSTypeGeoKey")
        epsg = int(getattr(code, "value", code)) if code is not None else None
        epsg = epsg if epsg not in (None, 0, 32767) else None
        unit_raw = keys.get("ProjLinearUnitsGeoKey")
        unit = int(getattr(unit_raw, "value", unit_raw)) if unit_raw is not None else None
        ref.epsg = epsg
        ref.crs_description = _describe(epsg, "projected")
        if unit is not None:
            if unit not in _UNIT_TO_METRE:
                ref.reason = f"Projected CRS uses an unsupported linear unit code ({unit})."
                return ref
            ref.linear_unit = _UNIT_NAMES[unit]
        elif epsg is not None and _metre_family(epsg):
            ref.linear_unit = "metre"
        else:
            ref.reason = ("Projected CRS without a linear-units key and without a recognised metre-based EPSG code: "
                          "pixel size cannot be converted to metres without assuming units.")
            return ref
        scale = _UNIT_TO_METRE[_unit_code(ref.linear_unit)]
        px = (ref.pixel_size[0] * scale, ref.pixel_size[1] * scale)
        if not (0.01 <= min(px) and max(px) <= 10000.0):
            ref.status, ref.reason = GeoStatus.INVALID, f"Implausible pixel size {px[0]:.4g} x {px[1]:.4g} m."
            return ref
        ref.nominal_pixel_size_m = px
    else:
        code = keys.get("GeographicTypeGeoKey")
        epsg = int(getattr(code, "value", code)) if code is not None else None
        ref.epsg = epsg if epsg not in (None, 0, 32767) else None
        ref.crs_description = _describe(ref.epsg, "geographic")
        ref.linear_unit = "degree"
        if abs(b) > 1e-12 or abs(d) > 1e-12:
            ref.reason = "Rotated or sheared transform in a geographic CRS is not supported for area estimation."
            return ref
        if not (1e-7 <= abs(a) <= 1.0 and 1e-7 <= abs(e) <= 1.0):
            ref.status, ref.reason = GeoStatus.INVALID, f"Implausible pixel size {abs(a):.3g} x {abs(e):.3g} degrees."
            return ref
        lat_top, lat_bottom = f, f + e * height
        if not (-90.0 <= min(lat_top, lat_bottom) and max(lat_top, lat_bottom) <= 90.0):
            ref.status, ref.reason = GeoStatus.INVALID, "Latitude range of the raster lies outside [-90, 90] degrees."
            return ref
        mid = math.radians((lat_top + lat_bottom) / 2.0)
        ref.nominal_pixel_size_m = (math.radians(abs(a)) * AUTHALIC_RADIUS_M * math.cos(mid),
                                    math.radians(abs(e)) * AUTHALIC_RADIUS_M)

    ref.status = GeoStatus.VERIFIED
    ref.reason = "Embedded GeoTIFF CRS, transform and units are internally consistent."
    return ref
