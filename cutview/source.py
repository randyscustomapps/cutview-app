"""What a field is: an elevation GeoTIFF (required) and, if he has them, an ortho photo, a field boundary
and existing drain lines. Everything is opened READ ONLY. Nothing is written next to his files.

Position rules (same as Field 1):
  * Use the file's own map position (CRS). If the elevation file has none, refuse and say so. No guessing.
  * If the CRS is in degrees (latitude / longitude), view it in the matching UTM zone. That only re-draws
    the same ground in metres; it is not a shift.
  * Heights are the file's own values. No 0.90 m constant, no other offset. If the heights are in feet the
    Open field window says so (and he can change it); they are turned into metres x 0.3048 only so the math
    is in metres, and shown again as feet (m x 3.28084).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys

import numpy as np
import pyogrio
import rasterio
from rasterio.crs import CRS

FROZEN = bool(getattr(sys, "frozen", False))
# Packaged (Cutview.exe): data/, my_ditches/ and cache/ sit next to the exe.
HERE = os.path.dirname(os.path.abspath(sys.executable)) if FROZEN else \
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(HERE, "data")


def _writable_dir(sub):
    """`sub` next to the app, or under %LOCALAPPDATA%\\Cutview if the app folder is read-only."""
    if os.access(HERE, os.W_OK):
        return os.path.join(HERE, sub)
    base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
    return os.path.join(base, "Cutview", sub)
FT_TO_M = 0.3048

RASTER_EXT = (".tif", ".tiff")
VECTOR_EXT = (".gpkg", ".shp", ".kml", ".geojson", ".json")
NOT_DTM = ("ditch", "cut", "correction", "shape", "puddle", "depth", "wet", "hillshade", "colour", "color",
           "relief", "slope", "rel_", "relative", "minus", "diff", "ortho", "rgb", "flow", "acc")
DTM_WORDS = ("dtm", "dem", "dsm", "elev", "height", "ground", "terrain", "surface")
ORTHO_WORDS = ("ortho", "photo", "rgb", "image", "mosaic")


class FieldOpenError(Exception):
    """Plain words for the farmer: why this field can not be opened."""


class FieldSource:
    """One field. `builtin` = the Field 1 copies in data/ (plan ditches, puddle raster, shape correction)."""

    def __init__(self, name, dtm, ortho=None, boundary=None, drain=None, z_units="m", builtin=False,
                 data_dir=None):
        self.name = name
        self.dtm = dtm
        self.ortho = ortho or None
        self.boundary = boundary or None        # "path" or "path|layer"
        self.drain = drain or None              # "path" or "path|layer"
        self.z_units = z_units                  # "m" or "ft" (the file's own height units)
        self.builtin = builtin
        self.data_dir = data_dir

    @classmethod
    def field1(cls, data_dir=DATA):
        return cls("Field 1", os.path.join(data_dir, "Field1_DTM_8cm_LidarBC_leveled.tif"),
                   os.path.join(data_dir, "Field1_ortho_10cm.tif"),
                   os.path.join(data_dir, "Field1_plan.gpkg") + "|field_boundary",
                   os.path.join(data_dir, "Field1_plan.gpkg") + "|existing_west_surface_drain",
                   "m", builtin=True, data_dir=data_dir)

    @property
    def z_scale(self):
        return FT_TO_M if self.z_units == "ft" else 1.0

    def key(self):
        """Short safe name for this field's own ditch file in my_ditches/."""
        if self.builtin:
            return "field1"
        slug = re.sub(r"[^A-Za-z0-9]+", "_", self.name).strip("_")[:30] or "field"
        h = hashlib.sha1(os.path.realpath(self.dtm).encode()).hexdigest()[:8]
        return f"{slug}_{h}"

    def to_json(self):
        return dict(name=self.name, dtm=self.dtm, ortho=self.ortho, boundary=self.boundary, drain=self.drain,
                    z_units=self.z_units, builtin=self.builtin)

    @classmethod
    def from_json(cls, d):
        if d.get("builtin"):
            return cls.field1()
        return cls(d["name"], d["dtm"], d.get("ortho"), d.get("boundary"), d.get("drain"), d.get("z_units", "m"))

    def missing(self):
        """Files that are not there any more (dtm first)."""
        out = []
        for k in ("dtm", "ortho", "boundary", "drain"):
            v = getattr(self, k)
            if v and not os.path.exists(split_layer(v)[0]):
                out.append((k, v))
        return out


def split_layer(spec):
    if spec and "|" in spec:
        p, lay = spec.rsplit("|", 1)
        return p, lay
    return spec, None


def pretty(name):
    """'existing_west_surface_drain' -> 'Existing west surface drain'."""
    t = re.sub(r"[_\-.]+", " ", name).strip()
    t = re.sub(r"\s+", " ", t)
    return (t[:1].upper() + t[1:])[:28] if t else ""


# ------------------------------------------------------------------ rasters
def guess_z_units(path):
    n = os.path.basename(path).lower()
    if re.search(r"(^|[_\-. ])(ft|feet|foot)([_\-. ]|$)", n) or n.endswith("ft.tif"):
        return "ft"
    try:
        with rasterio.open(path) as s:
            if s.units and s.units[0] and s.units[0].lower() in ("ft", "feet", "foot", "us survey foot"):
                return "ft"
            crs = s.crs
            if crs is not None:
                wkt = crs.to_wkt().lower()
                if "vert" in wkt and ("foot" in wkt.split("vert", 1)[1] or "feet" in wkt.split("vert", 1)[1]):
                    return "ft"
    except Exception:  # noqa: BLE001
        pass
    return "m"


def is_metre_projected(crs):
    if crs is None or crs.is_geographic:
        return False
    try:
        u = (crs.linear_units or "").lower()
    except Exception:  # noqa: BLE001
        u = ""
    return u in ("metre", "meter", "m", "metres", "meters")


def utm_for(lon, lat):
    zone = int((lon + 180) // 6) + 1
    return CRS.from_epsg((32600 if lat >= 0 else 32700) + zone)


def work_crs(ds):
    """(crs used inside Cutview, plain note or None). Raises FieldOpenError if the file has no CRS."""
    crs = ds.crs
    if crs is None:
        raise FieldOpenError(
            f"{os.path.basename(ds.name)} has no map position (no CRS / coordinate system saved in the file).\n\n"
            "Cutview will not guess where it is or shift it. Save the elevation file again with its "
            "coordinate system (for example from the drone software or QGIS), then open it.")
    if is_metre_projected(crs):
        return crs, None
    from rasterio.warp import transform
    b = ds.bounds
    lon, lat = transform(crs, "EPSG:4326", [(b.left + b.right) / 2], [(b.top + b.bottom) / 2])
    u = utm_for(lon[0], lat[0])
    why = "latitude / longitude" if crs.is_geographic else "not in metres"
    return u, (f"The elevation file's map position is {why}; it is shown in UTM ({u.to_string()}). "
               "Same ground, drawn in metres. Not shifted.")


def open_in(path, crs):
    """Open a raster in `crs` (a WarpedVRT if its own CRS differs). Raises FieldOpenError without CRS."""
    ds = rasterio.open(path)
    if ds.crs is None:
        ds.close()
        raise FieldOpenError(f"{os.path.basename(path)} has no map position (no CRS).")
    if ds.crs == crs:
        return ds
    from rasterio.vrt import WarpedVRT
    from rasterio.enums import Resampling
    return WarpedVRT(ds, crs=crs, resampling=Resampling.bilinear)


def raster_info(path):
    try:
        with rasterio.open(path) as s:
            return dict(count=s.count, dtype=s.dtypes[0], w=s.width, h=s.height, crs=s.crs)
    except Exception:  # noqa: BLE001
        return None


# ------------------------------------------------------------------ vectors
def vector_layers(path):
    try:
        return [(str(a), str(b)) for a, b in pyogrio.list_layers(path)]
    except Exception:  # noqa: BLE001
        return []


def pick_layer(path, kind):
    """Best layer in a vector file for 'boundary' (polygons) or 'drain' (lines). None if there is none."""
    lays = vector_layers(path)
    if kind == "boundary":
        polys = [n for n, g in lays if "Polygon" in g]
        for w in ("boundary", "field", "border"):
            for n in polys:
                if w in n.lower():
                    return n
        return polys[0] if polys else (lays[0][0] if len(lays) == 1 else None)
    lines = [n for n, g in lays if "Line" in g]
    for w in ("exist", "drain", "ditch"):
        for n in lines:
            low = n.lower()
            if w in low and not any(b in low for b in ("proposed", "dropped", "plan", "alt", "suggest")):
                return n
    return lines[0] if lines else (lays[0][0] if len(lays) == 1 else None)


def read_geoms(spec, kind, crs):
    """Shapely geometries from 'path' or 'path|layer', in `crs`. Returns (geoms, label, note)."""
    from rasterio.warp import transform_geom
    from shapely.geometry import mapping, shape
    from shapely import from_wkb
    path, layer = split_layer(spec)
    if layer is None:
        layer = pick_layer(path, kind)
    try:
        meta, _fid, geom, _f = pyogrio.raw.read(path, layer=layer)
    except Exception as e:  # noqa: BLE001
        return [], None, f"Could not read {os.path.basename(path)}: {e}"
    gs = [from_wkb(w) for w in geom if w is not None]
    src = meta.get("crs")
    label = pretty(layer if (layer and os.path.splitext(path)[1].lower() == ".gpkg") else
                   os.path.splitext(os.path.basename(path))[0])
    if not src:
        return [], label, (f"{os.path.basename(path)} has no map position (no CRS), so it is not shown. "
                           "Cutview does not guess where it goes.")
    src = CRS.from_user_input(src)
    if src != crs:
        gs = [shape(transform_geom(src, crs, mapping(g))) for g in gs]
    if kind == "boundary":
        gs = [g for g in gs if g.geom_type in ("Polygon", "MultiPolygon")]
        if not gs:
            return [], label, f"{os.path.basename(path)} has no field outline (polygon) in it."
    else:
        gs = [g for g in gs if g.geom_type in ("LineString", "MultiLineString", "Polygon", "MultiPolygon")]
        if not gs:
            return [], label, f"{os.path.basename(path)} has no lines in it."
    return gs, label, None


# ------------------------------------------------------------------ folder
def detect_folder(folder):
    """Guess the files in a field folder. Returns a FieldSource (dtm may be None) and plain notes."""
    folder = os.path.abspath(folder)
    files = sorted(os.listdir(folder))
    rast = [os.path.join(folder, f) for f in files if f.lower().endswith(RASTER_EXT)]
    vect = [os.path.join(folder, f) for f in files if f.lower().endswith(VECTOR_EXT)]
    dtm = ortho = None
    best = -1
    for p in rast:
        info = raster_info(p)
        if info is None:
            continue
        n = os.path.basename(p).lower()
        if info["count"] == 1 and info["dtype"].startswith("float") and not any(b in n for b in NOT_DTM):
            score = 2 if any(w in n for w in DTM_WORDS) else 1
            score += 0.5 if "dtm" in n else 0
            if score > best:
                best, dtm = score, p
    for p in rast:
        info = raster_info(p)
        n = os.path.basename(p).lower()
        if info and info["count"] >= 3 and any(w in n for w in ORTHO_WORDS):
            ortho = p
            break
    boundary = drain = None
    for p in vect:
        n = os.path.basename(p).lower()
        lays = vector_layers(p)
        if boundary is None:
            lay = pick_layer(p, "boundary")
            if lay and any("Polygon" in g for nn, g in lays if nn == lay):
                if len(lays) == 1 or any(w in lay.lower() for w in ("boundary", "field", "border")):
                    boundary = f"{p}|{lay}"
        if drain is None:
            # only an EXISTING drain is picked by itself (proposed lines in old projects are not drains)
            for nn, g in lays:
                if "Line" in g and ("exist" in nn.lower() or ("exist" in n and len(lays) == 1)):
                    drain = f"{p}|{nn}"
                    break
    if boundary is None:
        for p in vect:
            if p.lower().endswith(".kml") and "bound" in os.path.basename(p).lower():
                boundary = p
    name = os.path.basename(os.path.normpath(folder))
    src = FieldSource(pretty(name) or "Field", dtm, ortho, boundary, drain, guess_z_units(dtm) if dtm else "m")
    return src


# ------------------------------------------------------------------ remember the last field
def settings_dir():
    return os.environ.get("CUTVIEW_USER_DIR") or _writable_dir("my_ditches")


def cache_dir():
    """Worked-out puddle results, so the next open is quicker. Safe to delete at any time."""
    return os.environ.get("CUTVIEW_CACHE_DIR") or _writable_dir("cache")


def last_field_file():
    return os.path.join(settings_dir(), "last_field.json")


def save_last_field(src: FieldSource):
    d = settings_dir()
    os.makedirs(d, exist_ok=True)
    add_recent(src)
    p = last_field_file()
    if src.builtin:
        if os.path.exists(p):
            os.remove(p)                # nothing else opened: back to the Field 1 default
        return
    tmp = p + ".tmp"
    json.dump(src.to_json(), open(tmp, "w"), indent=1)
    os.replace(tmp, p)


def load_last_field():
    """The last field he opened, or Field 1 when nothing else was opened (or its files are gone)."""
    p = last_field_file()
    if os.path.exists(p):
        try:
            src = FieldSource.from_json(json.load(open(p)))
            if os.path.exists(src.dtm):
                return src
        except Exception:  # noqa: BLE001
            pass
    return FieldSource.field1()


# ------------------------------------------------------------------ start screen: bundled and recent fields
RECENT_MAX = 12


def recent_file():
    return os.path.join(settings_dir(), "recent_fields.json")


def _same(a: FieldSource, b: FieldSource):
    if a.builtin or b.builtin:
        return a.builtin and b.builtin
    return os.path.normcase(os.path.realpath(a.dtm)) == os.path.normcase(os.path.realpath(b.dtm))


def load_recent():
    """Fields he opened before, newest first. Field 1 is never in here (it is always on the start screen)."""
    p = recent_file()
    out = []
    try:
        for d in json.load(open(p, encoding="utf-8")):
            s = FieldSource.from_json(d)
            if not s.builtin and s.dtm and not any(_same(s, o) for o in out):
                out.append(s)
    except Exception:  # noqa: BLE001
        pass
    if not out:                      # older Cutview only remembered the last field
        try:
            s = FieldSource.from_json(json.load(open(last_field_file(), encoding="utf-8")))
            if not s.builtin and s.dtm:
                out.append(s)
        except Exception:  # noqa: BLE001
            pass
    return out[:RECENT_MAX]


def _save_recent(lst):
    d = settings_dir()
    os.makedirs(d, exist_ok=True)
    p = recent_file()
    tmp = p + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump([s.to_json() for s in lst[:RECENT_MAX]], f, indent=1)
    os.replace(tmp, p)


def add_recent(src: FieldSource):
    if src.builtin:
        return
    _save_recent([src] + [s for s in load_recent() if not _same(s, src)])


def remove_recent(src: FieldSource):
    """Only takes it off the list. His files and ditches are not touched."""
    _save_recent([s for s in load_recent() if not _same(s, src)])
    try:
        if _same(FieldSource.from_json(json.load(open(last_field_file(), encoding="utf-8"))), src):
            os.remove(last_field_file())
    except Exception:  # noqa: BLE001
        pass


def bundled_fields(data_dir=DATA):
    """Fields that come with Cutview: Field 1 in data/, plus any sub-folder of data/ with an elevation file."""
    out = []
    if os.path.exists(os.path.join(data_dir, "Field1_DTM_8cm_LidarBC_leveled.tif")):
        out.append(FieldSource.field1(data_dir))
    try:
        subs = sorted(e for e in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, e)))
    except OSError:
        subs = []
    for e in subs:
        try:
            s = detect_folder(os.path.join(data_dir, e))
        except Exception:  # noqa: BLE001
            continue
        if s.dtm:
            out.append(s)
    return out


def source_for_dtm(dtm):
    """He picked an elevation file: find the ortho, boundary and drain next to it (he can change them)."""
    folder = os.path.dirname(os.path.abspath(dtm))
    try:
        s = detect_folder(folder)
    except Exception:  # noqa: BLE001
        s = FieldSource(pretty(os.path.basename(folder)) or "Field", None)
    s.dtm = dtm
    s.z_units = guess_z_units(dtm)
    return s


def user_file_for(src: FieldSource):
    if src.builtin:
        return os.path.join(settings_dir(), "my_ditches.json")
    return os.path.join(settings_dir(), f"field_{src.key()}.json")


def finite_bounds_ok(arr):
    return bool(np.isfinite(arr).any())
