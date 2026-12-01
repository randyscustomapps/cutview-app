"""Field 1 data model: loads the copies in data/, keeps a working grid, the ditches, and the draped texture.

READ ONLY on every file in data/. Native RTK WGS84 ellipsoidal metres; no 0.90 m constant, no XY shift.
"""
from __future__ import annotations

import csv
import json
import math
import os
import time

import numpy as np
import rasterio
from rasterio import features
from rasterio.enums import Resampling
from rasterio.warp import reproject
from rasterio.windows import Window, from_bounds
from scipy import ndimage as nd
from shapely import from_wkb
from shapely.geometry import LineString
import pyogrio.raw

from shapely.ops import unary_union

from . import ditch as D
from . import hydro
from .puddles import filter_puddles
from .source import DATA, FROZEN, HERE, FieldOpenError, FieldSource, cache_dir, open_in, read_geoms, work_crs  # noqa: F401

F_DTM = "Field1_DTM_8cm_LidarBC_leveled.tif"            # ground surface for design and click heights
F_PLAN_DTM = "Field1_DTM_8cm_leveled_with_ditches.tif"   # used ONLY to read back the plan inverts
F_ORTHO = "Field1_ortho_10cm.tif"
F_SHAPE = "Field1_LidarBC_shape_correction_m.tif"
F_PLAN = "Field1_plan.gpkg"
F_TABLE = "Field1_plan_ditch_table.csv"
F_PLAN_LINES = "Field1_plan_lines.npz"   # copy of field1_plan_qgis/work/plan_lines.pkl (dense plan polylines)

ELEV_SCALES = {"Rainbow": "turbo", "Earth": "gist_earth", "Blue to yellow": "viridis", "Heat": "inferno", "Grey": "gray"}
PLAN_W_FT, PLAN_SLOPE = 8.0, 10.0
# whole-plan totals (field1_plan_qgis/work/plan_totals.json, read only): 8,559 ft, 6,797 yd3 with overlaps counted once
PLAN_TOTAL_FT, PLAN_TOTAL_YD3 = 8559, 6796.8

WORK_RES = 0.4        # m, working grid for ditch math, wash and hillshade texture
TILE = 400            # cells per top-of-cut contour tile

FACE_RGB = np.array([0.55, 0.38, 0.21], "f4")   # light brown cut wash
POOL_RGB = np.array([0.15, 0.45, 0.95], "f4")   # one blue for puddles
BOT_RGB = (78 / 255, 44 / 255, 16 / 255)        # dark brown: scraper bottom edges
TOP_RGB = (205 / 255, 150 / 255, 85 / 255)      # light brown: top of side slope
WEST = "west drain"                              # outlet name for the existing west surface drain
HS_MAX = 1.5                                     # hillshade factor range 0.3 .. 1.5, stored as u8 of hs / HS_MAX


def _t(msg, t0=[time.time()]):
    print(f"[cutview {time.time() - t0[0]:6.1f}s] {msg}", flush=True)


def read_layer(path, layer):
    meta, fid, geom, fields = pyogrio.raw.read(path, layer=layer)
    names = list(meta["fields"])
    rows = []
    for k, wkb in enumerate(geom):
        rows.append(dict(geometry=from_wkb(wkb), **{n: fields[i][k] for i, n in enumerate(names)}))
    return rows


def line_coords(geom):
    if geom.geom_type == "LineString":
        return [np.array(geom.coords)[:, :2]]
    if geom.geom_type == "MultiLineString":
        return [np.array(g.coords)[:, :2] for g in geom.geoms]
    if geom.geom_type == "Polygon":
        return [np.array(geom.exterior.coords)[:, :2]]
    if geom.geom_type == "MultiPolygon":
        return [np.array(p.exterior.coords)[:, :2] for p in geom.geoms]
    return []


class Ditch:
    """One ditch: centreline clicks (first = top end, last = outlet), settings, and computed results."""

    def __init__(self, name, verts, settings, kind="new", plan=None, table=None):
        self.name = name
        self.verts = np.asarray(verts, dtype="f8")
        self.settings = settings
        self.kind = kind                  # 'plan' (Field 1 plan), 'new' (his own) or 'suggested' (Suggest ditch)
        self.suggested = kind == "suggested"   # worked out by Suggest ditch (stays True after he keeps it)
        self.suggest_info = {}
        self.plan = plan                  # dict(x, y, s, inv, z, sv_verts) dense plan design, or None
        self.redesigned = False           # plan ditch whose settings or path were changed in Cutview
        self.path_changed = False         # plan ditch whose path was edited (then Cutview measures the map line)
        self.outlet = None                # name of the ditch it joins, or WEST (existing west drain), or None
        self.join = None                  # dict(name, bottom_z, ok, msg) after compute when it joins something
        self.too_shallow = None
        self.table = table or {}
        self.plan_settings = settings.copy()
        self.surf = None
        self.bbox = (0, 0, 0, 0)
        self.nums = {}
        self.edges = []

    @property
    def label(self):
        t = self.name
        if self.kind == "plan" and self.redesigned:
            t += " (changed)"
        elif self.kind == "suggested":
            t += " (suggested)"
        elif self.kind == "new":
            t += " (new)"
        return t

    @property
    def as_planned(self):
        return self.kind == "plan" and not self.redesigned and self.plan is not None

    def reset_to_plan(self):
        self.redesigned = False
        self.path_changed = False
        self.settings = self.plan_settings.copy()
        self.verts = self.plan["verts"]
        self.outlet = self.plan_outlet

    @property
    def plan_outlet(self):
        o = str(self.table.get("outlet", ""))
        return "D" + o.split()[-1] if o.startswith("joins drain") else None

    def to_json(self):
        return dict(name=self.name, verts=self.verts.tolist(), settings=self.settings.__dict__, kind=self.kind,
                    outlet=self.outlet, suggested=self.suggested)


class Field:
    def __init__(self, data_dir=DATA, res=WORK_RES, user_file=None, scraper_ft=8.0, source=None):
        src = source if source is not None else FieldSource.field1(data_dir)
        self.source = src
        self.is_field1 = bool(src.builtin)
        self.name = src.name
        self.notes = []                       # plain words shown after opening (missing CRS, no boundary ...)
        self.data_dir = src.data_dir or data_dir
        self.user_file = user_file
        self.scraper_ft = scraper_ft
        self.elev_scale = "Rainbow"
        self.z_scale = src.z_scale            # file height units -> metres (1.0, or 0.3048 for a feet file)
        self.height_word = "ellipsoid" if self.is_field1 else "from the file"
        p = lambda f: os.path.join(self.data_dir, f)
        _t(f"opening {src.name}")
        if self.is_field1:
            self.dtm = rasterio.open(p(F_DTM))
            self.crs = self.dtm.crs
        else:
            if not src.dtm or not os.path.exists(src.dtm):
                raise FieldOpenError("Pick the elevation file (DTM or DSM GeoTIFF) for this field.")
            try:
                raw = rasterio.open(src.dtm)
            except Exception as e:  # noqa: BLE001
                raise FieldOpenError(f"{os.path.basename(src.dtm)} could not be opened as a GeoTIFF.\n\n{e}")
            if raw.count < 1:
                raise FieldOpenError(f"{os.path.basename(src.dtm)} has no height values in it.")
            try:
                self.crs, note = work_crs(raw)
            finally:
                raw.close()
            if note:
                self.notes.append(note)
            self.dtm = open_in(src.dtm, self.crs)
            b = self.dtm.bounds
            native = abs(self.dtm.res[0])
            area = (b.right - b.left) * (b.top - b.bottom)
            res = max(WORK_RES, math.ceil(math.sqrt(area / 12e6) / 0.05) * 0.05)
            self.native_res = native
        self.native_res = abs(self.dtm.res[0])
        b = self.dtm.bounds
        nx = int((b.right - b.left) // res)
        ny = int((b.top - b.bottom) // res)
        if nx < 8 or ny < 8:
            raise FieldOpenError("This elevation file covers too small an area to show.")
        G = self.grid = D.Grid(b.left, b.top, res, nx, ny)
        self.cell_area = res * res
        rs = Resampling.bilinear if self.native_res > res * 1.01 else Resampling.average
        # read in strips so the full raster is never in memory at once (modest laptops)
        self.ground = np.full((ny, nx), np.nan, "f4")
        for a in range(0, ny, 250):
            b2 = min(a + 250, ny)
            win = from_bounds(G.x0, G.y0 - b2 * res, G.x0 + nx * res, G.y0 - a * res, self.dtm.transform)
            g = self.dtm.read(1, window=win, out_shape=(b2 - a, nx), resampling=rs, masked=True, boundless=True)
            g = g.filled(np.nan).astype("f4")
            g[g < -1000] = np.nan
            self.ground[a:b2] = g * self.z_scale if self.z_scale != 1.0 else g
        if not np.isfinite(self.ground).any():
            raise FieldOpenError(f"{os.path.basename(src.dtm)} has no height values in it (all empty).")
        _t(f"ground grid {nx}x{ny} at {res} m")
        self.transform = rasterio.transform.from_origin(G.x0, G.y0, res, res)
        self._open_ortho(src)
        # vectors
        if self.is_field1:
            plan = p(F_PLAN)
            self.boundary = read_layer(plan, "field_boundary")[0]["geometry"]
            self.vec = {
                "boundary": line_coords(self.boundary),
                "west": sum((line_coords(r["geometry"]) for r in read_layer(plan, "existing_west_surface_drain")), []),
                "dropped": sum((line_coords(r["geometry"]) for r in read_layer(plan, "dropped_old_lines_on_existing_drain")), []),
            }
            self.dropped_names = [r["ditch"] for r in read_layer(plan, "dropped_old_lines_on_existing_drain")]
            self.drain_label = "Existing drain"
            self.drain_short = "the existing drain"
        else:
            self.boundary = None
            self.vec = {"boundary": [], "west": [], "dropped": []}
            self.dropped_names = []
            self.drain_label = self.drain_short = None
            if src.boundary:
                gs, _lab, note = read_geoms(src.boundary, "boundary", self.crs)
                if note:
                    self.notes.append(note)
                if gs:
                    self.boundary = unary_union(gs)
                    self.vec["boundary"] = line_coords(self.boundary)
            else:
                self.notes.append("No field boundary picked: puddles are counted over the whole map.")
            if src.drain:
                gs, lab, note = read_geoms(src.drain, "drain", self.crs)
                if note:
                    self.notes.append(note)
                if gs:
                    self.vec["west"] = sum((line_coords(g) for g in gs), [])
                    self.drain_label = lab or "Existing drain"
                    self.drain_short = "the " + self.drain_label.lower()
        if self.boundary is not None:
            self.inside = ~features.geometry_mask([self.boundary], (ny, nx), self.transform)
        else:
            self.inside = np.isfinite(self.ground)
        # live puddles: water still sitting after rain (inches) on its own ~1 m grid; field mask on that grid
        pdp, pt = self._sitting_water_cached()
        self.pud_depth = pdp
        self.pud_transform = pt
        if self.boundary is not None:
            self.pud_inside = ~features.geometry_mask([self.boundary], pdp.shape, pt)
        else:
            self.pud_inside = np.isfinite(pdp)
        self.pud_cell_m2 = abs(pt.a * pt.e)
        # index of the puddle cell under each work-grid cell (nearest)
        self._pud_r = np.clip(((pt.f - G.ys()) / -pt.e).astype(int), 0, pdp.shape[0] - 1)
        self._pud_c = np.clip(((G.xs() - pt.c) / pt.a).astype(int), 0, pdp.shape[1] - 1)
        # fractional (cell-centre) position of each work cell on the puddle grid, for smooth edges
        self._pud_rf = np.clip((pt.f - G.ys()) / -pt.e - 0.5, 0, pdp.shape[0] - 1)
        self._pud_cf = np.clip((G.xs() - pt.c) / pt.a - 0.5, 0, pdp.shape[1] - 1)
        self.pud_min_in, self.pud_min_sqft = 2.0, 2500.0
        self.pud_small = filter_puddles(pdp, self.pud_inside, self.pud_min_in, self.pud_min_sqft, self.pud_cell_m2)
        self.pool_soft = self._pool_soft(self.pud_small, 0, G.ny, 0, G.nx)
        # shape correction (Field 1 only: separate file, layer off by default)
        sc = np.full((ny, nx), np.nan, "f4")
        if self.is_field1:
            with rasterio.open(p(F_SHAPE)) as s:
                reproject(rasterio.band(s, 1), sc, src_nodata=s.nodata, dst_nodata=np.nan, dst_transform=self.transform,
                          dst_crs=s.crs, resampling=Resampling.bilinear)
        self.shape_corr = sc
        self.shape_range = float(np.nanmax(np.abs(sc))) if np.isfinite(sc).any() else 1.0
        _t("vectors, puddles, shape correction")
        # layer data that never changes (display only; heights are not touched)
        fin = np.isfinite(self.ground) & self.inside
        if not fin.any():
            fin = np.isfinite(self.ground)
        self.zlo, self.zhi = (np.percentile(self.ground[fin], [2, 98]) if fin.any() else (0, 1))
        self.zref = float(np.median(self.ground[fin])) if fin.any() else 0.0
        self.zmin_all, self.zmax_all = float(np.nanmin(self.ground)), float(np.nanmax(self.ground))
        self.static = self._static_channels()
        # ditch state
        self.union = np.full((ny, nx), np.inf, "f4")
        self.newz = self.ground.copy()                       # min(ground, all ditch surfaces); NaN = no data
        self.hs = np.ones((ny, nx), "f4")
        self.dyn = np.zeros((ny, nx, 4), "u1")              # hillshade, cut wash, puddles, (spare)
        self.dyn[..., 2] = self.pool_soft
        self.ditches = []
        self.defaults = D.DitchSettings()
        self.top_tiles = {}
        self.opac = {}
        self.on = {}
        self.dirty = []
        if self.is_field1:
            self.load_plan()
        if user_file and os.path.exists(user_file):
            self.load_user(user_file)
        _t(f"{len(self.ditches)} ditches computed")
        self.refresh_boxes([(0, ny, 0, nx)], all_tiles=True)
        _t("surface, hillshade, lines ready")

    # ------------------------------------------------------------------ opening helpers
    def _open_ortho(self, src):
        """Ortho photo (optional). Low-res copy on the work grid; sharp tiles are read on demand."""
        G = self.grid
        ny, nx = G.ny, G.nx
        self.ortho_ds = None
        self.ortho_res = None
        self.ortho_stretch = None
        path = os.path.join(self.data_dir, F_ORTHO) if self.is_field1 else src.ortho
        self.ortho_path = path
        if path:
            try:
                ds = rasterio.open(path) if self.is_field1 else open_in(path, self.crs)
                if ds.count < 3:
                    self.notes.append(f"{os.path.basename(path)} is not a colour photo (needs 3 colour bands); "
                                      "not shown.")
                    ds = None
            except FieldOpenError as e:
                self.notes.append(str(e) + " The photo is not shown. Cutview does not guess where it goes.")
                ds = None
            except Exception as e:  # noqa: BLE001
                self.notes.append(f"Could not open the photo {os.path.basename(path)}: {e}")
                ds = None
            if ds is not None:
                self.ortho_ds = ds
                self.ortho_res = abs(ds.res[0])
                if ds.dtypes[0] != "uint8":
                    # 16-bit / float photos: stretch each band 2-98 % to 0..255 for display only
                    ov = ds.read([1, 2, 3], out_shape=(3, 256, 256), masked=True)
                    lo = [float(np.percentile(b.compressed(), 2)) if b.count() else 0.0 for b in ov]
                    hi = [float(np.percentile(b.compressed(), 98)) if b.count() else 1.0 for b in ov]
                    self.ortho_stretch = (np.array(lo, "f4"), np.array(hi, "f4"))
        if self.ortho_ds is not None:
            self.ortho = self.read_ortho(G.x0, G.y0 - ny * G.res, G.x0 + nx * G.res, G.y0, (ny, nx))
            _t("ortho")
        else:
            self.ortho_path = None
            self.ortho = np.zeros((ny, nx, 3), "u1")

    @property
    def has_ortho(self):
        return self.ortho_ds is not None

    def read_ortho(self, x0, ys, x1, yn, shape):
        """Ortho RGB (h, w, 3) uint8 for a map box, north up. Display only."""
        o = self.ortho_ds
        w = from_bounds(x0, ys, x1, yn, o.transform)
        a = o.read([1, 2, 3], window=w, out_shape=(3,) + tuple(shape), resampling=Resampling.average,
                   boundless=True, fill_value=0).transpose(1, 2, 0)
        if self.ortho_stretch is not None:
            lo, hi = self.ortho_stretch
            a = np.clip((a.astype("f4") - lo) / np.maximum(hi - lo, 1e-6) * 255, 0, 255)
        return np.ascontiguousarray(a.astype("u1"))

    def _sitting_water_cached(self):
        """Drain channels and sitting-water depth, from cache/ when this DTM, its drain lines and the
        puddle code are unchanged (the result is the same either way; it only skips ~2 s of work)."""
        key = self._sitting_key()
        path = os.path.join(cache_dir(), f"sitting_{key}.npz") if key else None
        if path and os.path.exists(path):
            try:
                c = np.load(path)
                n = int(c["n"])
                self.drain_channels = [{k: c[f"c{i}_{k}"] for k in ("lx", "ly", "s", "z", "run")} for i in range(n)]
                pt = rasterio.Affine(*c["pt"][:6])
                _t(f"puddles from cache ({path})")
                return c["dep"], pt
            except Exception as e:  # noqa: BLE001  (bad cache: just work it out again)
                print("puddle cache not used:", e, flush=True)
        self.drain_channels = self._drain_channels()
        dep, pt = self._pond_depth_live()
        if path:
            try:
                os.makedirs(os.path.dirname(path), exist_ok=True)
                arrs = {f"c{i}_{k}": ch[k] for i, ch in enumerate(self.drain_channels) for k in ch}
                tmp = path + ".tmp.npz"
                np.savez_compressed(tmp, dep=dep, pt=np.array(tuple(pt)), n=len(self.drain_channels), **arrs)
                os.replace(tmp, path)
            except OSError as e:
                print("puddle cache not saved:", e, flush=True)
        return dep, pt

    def _sitting_key(self):
        import hashlib
        try:
            h = hashlib.sha1()
            p = os.path.realpath(self.dtm.name)
            st = os.stat(p)
            h.update(f"{p}|{st.st_size}|{st.st_mtime_ns}|{self.z_scale}|{self.grid}".encode())
            for ln in self.vec["west"]:
                h.update(np.ascontiguousarray(ln, "f8").tobytes())
            if FROZEN:
                import sys
                h.update(f"{sys.executable}|{os.stat(sys.executable).st_mtime_ns}".encode())
            else:
                for mod in (hydro.__file__, __file__):
                    h.update(open(mod, "rb").read())
            return h.hexdigest()[:20]
        except (OSError, AttributeError):
            return None

    def _drain_channels(self):
        """Each existing drain line on this field: channel bottom from the elevation file and the surface
        water can run down it (sills knocked down only). Used only for sitting water, never for the 3D
        ground, hover heights or ditch math."""
        out = []
        for ln in self.vec["west"]:
            if len(ln) < 2:
                continue
            cb = hydro.channel_bottom(self.dtm, ln, self.z_scale)
            if cb is None:
                continue
            order, run = hydro.downhill(cb["z"])
            out.append(dict(lx=cb["lx"][order], ly=cb["ly"][order], s=cb["s"][order], z=cb["z"][order], run=run))
        return out

    def _pond_depth_live(self):
        """Water still sitting after rain (inches) from this field's own elevation, about 1 m cells.
        Field 1: the 8 cm DTM averaged 12 x 12 (0.96 m), the same grid as the old puddle raster."""
        G = self.grid
        W, H = G.nx * G.res, G.ny * G.res
        pres = max(1.0, self.native_res, math.sqrt(W * H / 3.0e6))
        t = time.time()
        T = self.dtm.transform
        k = int(pres / self.native_res)
        plain = isinstance(self.dtm, rasterio.io.DatasetReader) and T.b == 0 and T.d == 0 and T.e < 0
        if plain and k >= 2:
            pres = round(k * self.native_res, 9)
            pnx, pny = max(int(W // pres), 2), max(int(H // pres), 2)
            z = hydro.block_mean_file(self.dtm.name, k, (pny, pnx), self.z_scale)
        else:
            pnx, pny = max(int(W // pres), 2), max(int(H // pres), 2)
            win = from_bounds(G.x0, G.y0 - pny * pres, G.x0 + pnx * pres, G.y0, T)
            rs = Resampling.bilinear if self.native_res > pres * 1.01 else Resampling.average
            z = self.dtm.read(1, window=win, out_shape=(pny, pnx), resampling=rs, masked=True, boundless=True)
            z = z.filled(np.nan).astype("f8")
            z[z < -1000] = np.nan
            z *= self.z_scale
        pt = rasterio.transform.from_origin(G.x0, G.y0, pres, pres)
        dep = hydro.sitting_water_in(z, pt, self.drain_channels)
        _t(f"puddles worked out from this field's elevation ({pnx}x{pny} at {pres:.2f} m, "
           f"{len(self.drain_channels)} existing drain lines, {time.time() - t:.1f} s)")
        return dep, pt

    def _static_channels(self):
        """RGBA u8 per work cell: elevation 0..1 (2-98 % stretch), shape correction 0..1, shape valid,
        and 255 = inside the field, 128 = outside the field, 0 = no map data."""
        from matplotlib import colormaps  # noqa: F401  (keeps the import cost out of the first paint)
        ny, nx = self.ground.shape
        out = np.zeros((ny, nx, 4), "u1")
        for a in range(0, ny, 512):
            b = min(a + 512, ny)
            g = self.ground[a:b]
            with np.errstate(invalid="ignore"):
                t = np.clip((g - self.zlo) / max(self.zhi - self.zlo, 1e-6), 0, 1)
                sc = self.shape_corr[a:b]
                ts = np.clip(0.5 + 0.5 * sc / max(self.shape_range, 1e-6), 0, 1)
            out[a:b, :, 0] = np.nan_to_num(t * 255)
            out[a:b, :, 1] = np.nan_to_num(ts * 255, nan=127)
            out[a:b, :, 2] = np.isfinite(sc) * 255
            out[a:b, :, 3] = np.where(np.isfinite(g), np.where(self.inside[a:b], 255, 128), 0)
        return out

    # ------------------------------------------------------------------ plan
    def load_plan(self):
        """Plan ditches: numbers from the ditch table, path/invert/ground from the dense plan polylines."""
        p = lambda f: os.path.join(self.data_dir, f)
        table = {r["ditch"]: r for r in csv.DictReader(open(p(F_TABLE)))}
        if os.path.exists(p(F_PLAN_LINES)):
            L = np.load(p(F_PLAN_LINES))
            names = sorted({k.split("_")[0] for k in L.files}, key=lambda n: int(n[1:]))
            for name in names:
                dx, dy, inv, z, sd = (L[f"{name}_{k}"] for k in ("dx", "dy", "inv", "z", "sd"))
                k = np.r_[np.arange(0, len(sd), 5), len(sd) - 1] if (len(sd) - 1) % 5 else np.arange(0, len(sd), 5)
                ln = LineString(np.c_[dx, dy])
                sv_idx = []
                simp = np.array(ln.simplify(0.05).coords)
                # arc position (dense) of each simplified vertex
                j = 0
                for v in simp:
                    while j < len(dx) - 1 and (dx[j] - v[0]) ** 2 + (dy[j] - v[1]) ** 2 > 1e-10:
                        j += 1
                    sv_idx.append(j)
                edit = np.array(ln.simplify(1.0).coords)
                plan = dict(x=dx[k], y=dy[k], s=sd[k], inv=inv[k], z=z[k], surf_verts=simp, surf_s=sd[sv_idx], verts=edit)
                st = D.DitchSettings(min_depth_ft=round(0.10 * D.M2FT, 2))
                d = Ditch(name, edit, st, "plan", plan=plan, table=table.get(name, {}))
                d.outlet = d.plan_outlet
                self.compute(d)
                self.ditches.append(d)
            return
        rows = read_layer(p(F_PLAN), "proposed_drain_centrelines")
        with rasterio.open(p(F_PLAN_DTM)) as pd:
            for r in rows:
                ln = r["geometry"]
                verts = np.array(ln.coords)[:, :2]
                x, y, s = D.stations(verts, 0.5)
                inv = np.array([v[0] for v in pd.sample(list(zip(x, y)))], "f8")
                inv[inv < -1000] = np.nan
                if np.isnan(inv).any():
                    ok = np.isfinite(inv)
                    inv = np.interp(s, s[ok], inv[ok])
                t = table.get(r["ditch"], {})
                end_z = float(t["bottom_end_z"]) if t.get("bottom_end_z") else None
                inv = D.clean_plan_invert(inv, s, end_z=end_z)
                plan = dict(x=x, y=y, s=s, inv=inv, z=self.ground_at(x, y), surf_verts=verts, surf_s=None, verts=verts)
                d = Ditch(r["ditch"], verts, D.DitchSettings(min_depth_ft=round(0.10 * D.M2FT, 2)), "plan",
                          plan=plan, table=t)
                self.compute(d)
                self.ditches.append(d)

    def load_user(self, path):
        try:
            data = json.load(open(path))
        except Exception as e:  # noqa: BLE001
            print("could not read", path, e)
            return
        if "defaults" in data:
            self.defaults = D.DitchSettings(**data["defaults"])
        self.scraper_ft = float(data.get("scraper_ft", self.scraper_ft))
        for item in data.get("ditches", []):
            if item.get("kind", "new") != "new":
                continue
            d = Ditch(item["name"], item["verts"], D.DitchSettings(**item["settings"]), "new")
            d.outlet = item.get("outlet")
            d.suggested = bool(item.get("suggested", False))
            if len(d.verts) >= 2:
                self.compute(d)
                self.ditches.append(d)

    def save_user(self):
        if not self.user_file:
            return
        os.makedirs(os.path.dirname(self.user_file), exist_ok=True)
        data = dict(note="Ditches drawn in Cutview. Not a tractor file.",
                    defaults=self.defaults.__dict__, scraper_ft=self.scraper_ft,
                    ditches=[d.to_json() for d in self.ditches if d.kind == "new"])
        tmp = self.user_file + ".tmp"
        json.dump(data, open(tmp, "w"), indent=1)
        os.replace(tmp, self.user_file)

    def next_name(self, base="New "):
        used = {d.name for d in self.ditches}
        k = 1
        while f"{base}{k}" in used:
            k += 1
        return f"{base}{k}"

    # ------------------------------------------------------------------ ditch math
    def ground_at(self, x, y):
        return D.sample(self.grid, self.ground, x, y)

    def union_at(self, x, y):
        return D.sample_nearest(self.grid, self.union, x, y)

    def surface_at(self, x, y):
        """New surface (ground with the ditches cut in), bilinear on the work grid. NaN outside the map."""
        return D.sample(self.grid, self.newz, x, y)

    def compute(self, d: Ditch):
        """Design (or read) the invert and build this ditch's trapezoid surface. Union is updated separately.

        Numbers (d.nums['source']):
          'plan table'   plan ditch as planned, 8 ft / 10 deg: length, grade, max cut, dirt straight from the CSV
          'plan+cutview' plan ditch as planned but another scraper width / side slope: plan line and invert,
                         dirt and top width worked out by Cutview
          'cutview'      new ditch, or a plan ditch the user changed: everything worked out by Cutview
        """
        d.settings.bottom_ft = self.scraper_ft            # app-wide scraper width
        st = d.settings.validate()
        d.settings = st
        d.join = None
        too_shallow = None
        if d.as_planned:
            P = d.plan
            x, y, s, inv, zg = P["x"], P["y"], P["s"], P["inv"], P["z"]
            too_deep = np.zeros(len(s), bool)
            sverts, ssv = P["surf_verts"], P["surf_s"]
        else:
            if d.kind == "plan" and not d.path_changed:
                # settings changed, path not: keep the plan line and its stationing (same as the table)
                P = d.plan
                x, y, s = P["x"], P["y"], P["s"]
                zg = self.ground_at(x, y)
                sverts, ssv = P["surf_verts"], P["surf_s"]
            else:
                x, y, s = D.stations(d.verts, 0.5)
                zg = self.ground_at(x, y)
                sverts, ssv = d.verts, None
            zs = D.smooth_profile(zg, s, 1.0)
            out = self.outlet_bottom(d, x[-1], y[-1])
            if out is None:
                inv, too_deep = D.design_invert(s, zs, st)
            else:
                name, end_z, ramp = out
                inv, too_deep, too_shallow = D.design_invert_outlet(s, zs, st, end_z, ramp)
                bad = too_shallow & (np.arange(len(s)) < len(s) - 1)
                d.join = dict(name=name, bottom_z=end_z, ok=not bad.any(),
                              short_ft=float(np.sum(np.diff(s)[bad[1:]])) * D.M2FT if bad.any() else 0.0,
                              first_ft=float(s[bad][0]) * D.M2FT if bad.any() else 0.0)
        d.too_shallow = too_shallow
        cutc = zg - inv
        mc = float(np.nanmax(cutc)) if np.isfinite(cutc).any() else 0.0
        R = D.corridor_radius(st, mc)
        r0, r1, c0, c1, surf = D.ditch_surface(self.grid, sverts, s, inv, st, R, s_verts=ssv)
        d.bbox = (r0, r1, c0, c1)
        d.surf = surf.astype("f4")
        vol = D.volume_m3(np.nan_to_num(self.ground[r0:r1, c0:c1], nan=-1e9), surf, self.cell_area)
        d.x, d.y, d.s, d.zg, d.inv, d.too_deep = x, y, s, zg, inv, too_deep
        d.nums = D.summarize(s, np.where(np.isfinite(zg), zg, inv), inv, st, vol, too_deep)
        d.nums["source"] = "cutview"
        t = d.table
        if d.as_planned and t:
            d.nums.update(length_ft=float(t["length_ft"]), grade_avg_pct=float(t["grade_avg_pct"]),
                          max_cut_ft=float(t["max_cut_ft"]))
            if abs(st.bottom_ft - PLAN_W_FT) < 1e-6 and abs(st.slope_deg - PLAN_SLOPE) < 1e-6:
                d.nums.update(volume_yd3=float(t["cut_yd3"]), top_width_max_ft=float(t["top_width_at_max_ft"]),
                              source="plan table")
            else:
                d.nums["source"] = "plan+cutview"

    # ------------------------------------------------------------------ outlets (joins)
    def outlet_bottom(self, d, x, y):
        """(name, bottom elevation m, ramp length m) of what ditch d drains into at its last point, or None."""
        if not d.outlet:
            return None
        if d.outlet == WEST:
            # the existing drain has no design: its bottom is the lowest map ground within 2 m of the outlet
            r = 2.0
            xs = x + np.linspace(-r, r, 11)
            X, Y = np.meshgrid(xs, y + np.linspace(-r, r, 11))
            z = self.ground_at(X.ravel(), Y.ravel())
            if not np.isfinite(z).any():
                return None
            return WEST, float(np.nanmin(z)), 3.0
        rec = next((o for o in self.ditches if o.name == d.outlet and o is not d and hasattr(o, "inv")), None)
        if rec is None:
            return None
        k, _ = self.station_at(rec, x, y)
        cut = max(float(rec.zg[k] - rec.inv[k]), 0.0)
        ramp = rec.settings.half_bottom_m + cut / rec.settings.tan
        return rec.name, float(rec.inv[k]), max(ramp, 3.0)

    def snap_target(self, x, y, exclude=None, tol=None):
        """Point on an existing ditch centreline (or the west drain) near (x, y), for a new ditch outlet.
        Returns (x, y, name) or None. Ditches win over the west drain."""
        best = None
        for d in self.ditches:
            if d is exclude or not hasattr(d, "x"):
                continue
            lim = tol if tol is not None else max(2.5, d.settings.half_bottom_m + 1.0)
            dist = np.hypot(d.x - x, d.y - y)
            k = int(np.argmin(dist))
            if dist[k] <= lim and (best is None or dist[k] < best[0]):
                best = (float(dist[k]), float(d.x[k]), float(d.y[k]), d.name)
        if best is not None:
            return best[1:]
        lim = tol if tol is not None else 3.0
        for ln in self.vec["west"]:
            L = LineString(ln)
            from shapely.geometry import Point
            pt = Point(x, y)
            if L.distance(pt) <= lim:
                q = L.interpolate(L.project(pt))
                return float(q.x), float(q.y), WEST
        return None

    def dependents(self, d):
        return [o for o in self.ditches if o is not d and o.outlet == d.name and not o.as_planned]

    def bbox_union(self, *boxes):
        boxes = [b for b in boxes if b and b[1] > b[0] and b[3] > b[2]]
        if not boxes:
            return None
        return (min(b[0] for b in boxes), max(b[1] for b in boxes), min(b[2] for b in boxes), max(b[3] for b in boxes))

    def set_ditch(self, d: Ditch, old_bbox=None):
        """Recompute one ditch (and new ditches that drain into it) and refresh what they touch.
        Returns the list of changed boxes."""
        boxes = [old_bbox]
        todo, seen = [d], set()
        while todo:
            o = todo.pop(0)
            if id(o) in seen:
                continue
            seen.add(id(o))
            boxes.append(o.bbox)
            self.compute(o)
            boxes.append(o.bbox)
            todo.extend(self.dependents(o))
        self.refresh_boxes(boxes)
        return self.dirty

    def remove_ditch(self, d: Ditch):
        bb = d.bbox
        self.ditches.remove(d)
        for o in self.ditches:
            if o.outlet == d.name and o.kind in ("new", "suggested"):
                o.outlet = None
        self.refresh_boxes([bb])
        return self.dirty

    @staticmethod
    def merge_boxes(boxes, gap=60):
        """Merge overlapping / nearby (r0, r1, c0, c1) boxes."""
        bs = [list(b) for b in boxes if b and b[1] > b[0] and b[3] > b[2]]
        changed = True
        while changed and len(bs) > 1:
            changed = False
            out = []
            while bs:
                a = bs.pop()
                k = 0
                while k < len(bs):
                    b = bs[k]
                    if a[0] <= b[1] + gap and b[0] <= a[1] + gap and a[2] <= b[3] + gap and b[2] <= a[3] + gap:
                        a = [min(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), max(a[3], b[3])]
                        bs.pop(k)
                        changed = True
                    else:
                        k += 1
                out.append(a)
            bs = out
        return [tuple(b) for b in bs]

    def refresh_boxes(self, boxes, all_tiles=False):
        """Rebuild union, new surface, hillshade, wash and lines inside the given boxes only."""
        G = self.grid
        pad = 4
        done = []
        for (r0, r1, c0, c1) in self.merge_boxes(boxes):
            r0, r1 = max(r0 - pad, 0), min(r1 + pad, G.ny)
            c0, c1 = max(c0 - pad, 0), min(c1 + pad, G.nx)
            self._refresh_one(r0, r1, c0, c1)
            done.append((r0, r1, c0, c1))
        # brown lines
        hit = [d for d in self.ditches if any(d.bbox[1] > b[0] - 50 and d.bbox[0] < b[1] + 50 and
                                              d.bbox[3] > b[2] - 50 and d.bbox[2] < b[3] + 50 for b in done)]
        for d in (self.ditches if all_tiles else hit):
            d.edges = D.bottom_edge_lines(d.x, d.y, d.inv, d.settings, self.ground_at, self.union_at)
        T = TILE
        tiles = set()
        for (r0, r1, c0, c1) in done:
            for ti in range(r0 // T, (r1 - 1) // T + 1):
                for tj in range(c0 // T, (c1 - 1) // T + 1):
                    tiles.add((ti, tj))
        for key in tiles:
            self.top_tiles[key] = self.top_lines_tile(*key)
        self.dirty = done
        return done

    def refresh_region(self, r0, r1, c0, c1, all_tiles=False):
        return self.refresh_boxes([(r0, r1, c0, c1)], all_tiles)

    def _refresh_one(self, r0, r1, c0, c1):
        G = self.grid
        u = np.full((r1 - r0, c1 - c0), np.inf, "f4")
        for d in self.ditches:
            a0, a1, b0, b1 = d.bbox
            i0, i1, j0, j1 = max(a0, r0), min(a1, r1), max(b0, c0), min(b1, c1)
            if i1 > i0 and j1 > j0:
                np.minimum(u[i0 - r0:i1 - r0, j0 - c0:j1 - c0], d.surf[i0 - a0:i1 - a0, j0 - b0:j1 - b0],
                           out=u[i0 - r0:i1 - r0, j0 - c0:j1 - c0])
        self.union[r0:r1, c0:c1] = u
        with np.errstate(invalid="ignore"):
            self.newz[r0:r1, c0:c1] = np.minimum(self.ground[r0:r1, c0:c1], u)
        # hillshade of the new surface (with a margin for the gradient), in strips to keep memory low
        k0, k1 = max(c0 - 6, 0), min(c1 + 6, G.nx)
        for a in range(r0, r1, 400):
            b = min(a + 400, r1)
            h0, h1 = max(a - 6, 0), min(b + 6, G.ny)
            hs = hillshade(self.newz[h0:h1, k0:k1], G.res)[a - h0:b - h0, c0 - k0:c1 - k0]
            self.hs[a:b, c0:c1] = hs
            self.dyn[a:b, c0:c1, 0] = np.clip(hs / HS_MAX * 255, 0, 255)
        c = self.cut(r0, r1, c0, c1)
        self.dyn[r0:r1, c0:c1, 1] = (np.clip(c / 0.02, 0, 1) * 255).astype("u1")

    def new_surface(self, r0, r1, c0, c1):
        return self.newz[r0:r1, c0:c1]

    def cut(self, r0, r1, c0, c1):
        g = self.ground[r0:r1, c0:c1]
        with np.errstate(invalid="ignore"):
            c = g - np.minimum(g, self.union[r0:r1, c0:c1])
        return np.where(np.isfinite(c), c, 0.0)

    def top_lines_tile(self, ti, tj):
        import contourpy
        G = self.grid
        r0, c0 = ti * TILE, tj * TILE
        r1, c1 = min(r0 + TILE + 1, G.ny), min(c0 + TILE + 1, G.nx)
        c = self.cut(r0, r1, c0, c1)
        if c.max() < 0.01:
            return []
        xs = G.xs(c0, c1)
        ys = G.ys(r0, r1)
        gen = contourpy.contour_generator(xs, ys[::-1], c[::-1].astype("f8"))
        out = []
        for seg in gen.lines(0.01):
            if len(seg) >= 3 and np.hypot(*np.diff(seg, axis=0).T).sum() >= 2.0:
                out.append(seg)
        return out

    def top_lines(self):
        return [s for v in self.top_tiles.values() for s in v]

    def total_union_yd3(self):
        tot = 0.0
        for k in range(0, self.grid.ny, 512):
            tot += float(self.cut(k, min(k + 512, self.grid.ny), 0, self.grid.nx).sum())
        return D.m3_to_yd3(tot * self.cell_area)

    # ------------------------------------------------------------------ heights
    def height_8cm(self, x, y):
        """Ground height (m) read from the full-resolution elevation file, bilinear. NaN outside data.
        Field 1: ellipsoid metres from the 8 cm DTM. Other fields: the file's own heights (feet files x 0.3048)."""
        T = self.dtm.transform
        c = (x - T.c) / T.a - 0.5
        r = (y - T.f) / T.e - 0.5
        c0, r0 = int(math.floor(c)), int(math.floor(r))
        if c0 < 0 or r0 < 0 or c0 + 1 >= self.dtm.width or r0 + 1 >= self.dtm.height:
            return float("nan")
        a = self.dtm.read(1, window=Window(c0, r0, 2, 2)).astype("f8")
        if self.dtm.nodata is not None:
            a[a == self.dtm.nodata] = np.nan
        a[a < -1000] = np.nan
        a *= self.z_scale
        fc, fr = c - c0, r - r0
        w = np.array([[(1 - fr) * (1 - fc), (1 - fr) * fc], [fr * (1 - fc), fr * fc]])
        ok = np.isfinite(a)
        if not ok.any():
            return float("nan")
        return float((np.where(ok, a, 0) * w).sum() / (w * ok).sum())

    def refresh_union(self, boxes):
        """Union of ditch surfaces and the new surface only (no hillshade / lines): fast, for Suggest ditch."""
        G = self.grid
        for (r0, r1, c0, c1) in self.merge_boxes(boxes):
            r0, r1, c0, c1 = max(r0, 0), min(r1, G.ny), max(c0, 0), min(c1, G.nx)
            u = np.full((r1 - r0, c1 - c0), np.inf, "f4")
            for d in self.ditches:
                a0, a1, b0, b1 = d.bbox
                i0, i1, j0, j1 = max(a0, r0), min(a1, r1), max(b0, c0), min(b1, c1)
                if i1 > i0 and j1 > j0 and d.surf is not None:
                    np.minimum(u[i0 - r0:i1 - r0, j0 - c0:j1 - c0], d.surf[i0 - a0:i1 - a0, j0 - b0:j1 - b0],
                               out=u[i0 - r0:i1 - r0, j0 - c0:j1 - c0])
            self.union[r0:r1, c0:c1] = u
            with np.errstate(invalid="ignore"):
                self.newz[r0:r1, c0:c1] = np.minimum(self.ground[r0:r1, c0:c1], u)

    def pond_now_k(self):
        """Work cells per side of one 'still holds water' cell (about 1 m)."""
        return max(1, int(math.ceil(1.0 / self.grid.res - 1e-9)))

    def pond_now(self):
        """Pond depth (inches) on the CURRENT surface (ground with every ditch cut in), ~1 m cells,
        and the field mask on that grid. Used by Suggest ditch to see which puddles still hold water."""
        k = self.pond_now_k()
        z = hydro.block_reduce(self.newz, k, "min")       # min keeps narrow ditch bottoms connected
        ins = hydro.block_reduce(self.inside.astype("f4"), k, "mean") >= 0.5
        G = self.grid
        t = rasterio.transform.from_origin(G.x0, G.y0, k * G.res, k * G.res)
        return hydro.sitting_water_in(z, t, self.drain_channels), ins, k

    def set_puddles(self, min_in, min_sqft):
        """Re-filter puddles; returns the work-grid bbox that changed (or None)."""
        self.pud_min_in, self.pud_min_sqft = float(min_in), float(min_sqft)
        small = filter_puddles(self.pud_depth, self.pud_inside, min_in, min_sqft, self.pud_cell_m2)
        diff = small != self.pud_small
        self.pud_small = small
        if not diff.any():
            return None
        rr = np.where(diff.any(axis=1))[0]
        cc = np.where(diff.any(axis=0))[0]
        rows = np.where((self._pud_r >= rr[0]) & (self._pud_r <= rr[-1]))[0]
        cols = np.where((self._pud_c >= cc[0]) & (self._pud_c <= cc[-1]))[0]
        bb = (int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1)
        r0, r1, c0, c1 = bb
        m = self._pool_soft(small, r0, r1, c0, c1)
        self.pool_soft[r0:r1, c0:c1] = m
        self.dyn[r0:r1, c0:c1, 2] = m
        return bb

    def _pool_soft(self, small, r0, r1, c0, c1):
        """Puddle mask (1 m cells) on work cells, bilinear (0..255) so edges are smooth, not 1 m blocks.
        The 3D view draws blue where this is above one half (same puddles, softer edge)."""
        M = small.astype("f4")
        H, W = M.shape
        rf, cf = self._pud_rf[r0:r1], self._pud_cf[c0:c1]
        ra = np.minimum(np.floor(rf).astype(int), H - 1)
        ca = np.minimum(np.floor(cf).astype(int), W - 1)
        rb, cb = np.minimum(ra + 1, H - 1), np.minimum(ca + 1, W - 1)
        fr = (rf - ra).astype("f4")[:, None]
        fc = (cf - ca).astype("f4")[None, :]
        A = M[ra] * (1 - fr) + M[rb] * fr
        out = A[:, ca] * (1 - fc) + A[:, cb] * fc
        return (out * 255).astype("u1")

    def set_scraper(self, ft):
        """App-wide scraper width: recompute every ditch, refresh only around the ditches."""
        self.scraper_ft = float(ft)
        boxes = []
        for d in self.ditches:
            boxes.append(d.bbox)
            self.compute(d)
            boxes.append(d.bbox)
        self.refresh_boxes(boxes, all_tiles=True)
        return self.dirty

    def all_as_planned(self):
        return (self.is_field1 and bool(self.ditches) and all(d.as_planned for d in self.ditches) and abs(self.scraper_ft - PLAN_W_FT) < 1e-6
                and all(abs(d.settings.slope_deg - PLAN_SLOPE) < 1e-6 for d in self.ditches))

    def station_at(self, d, x, y):
        """Nearest station on ditch d to (x, y): (index, distance m)."""
        dist = np.hypot(d.x - x, d.y - y)
        k = int(np.argmin(dist))
        return k, float(dist[k])

    def ditch_at(self, x, y, tol=6.0, prefer=None):
        """Ditch under (x, y): within its top width (or `tol` m) of the centreline. `prefer` wins overlaps."""
        if prefer is not None and prefer in self.ditches and hasattr(prefer, "x"):
            lim = max(tol, prefer.nums.get("top_width_max_ft", 0) * D.FT2M / 2)
            if np.hypot(prefer.x - x, prefer.y - y).min() < lim:
                return prefer
        best, bd = None, tol
        for d in self.ditches:
            if not hasattr(d, "x"):
                continue
            dist = np.hypot(d.x - x, d.y - y).min()
            lim = max(tol, d.nums.get("top_width_max_ft", 0) * D.FT2M / 2)
            if dist < lim and (best is None or dist < bd):
                best, bd = d, dist
        return best


def hillshade(z, res, az=215.0, alt=35.0):
    """Shading factor (flat ground = 1), from a NaN-filled, lightly smoothed surface."""
    z = np.asarray(z, "f8")
    fin = np.isfinite(z)
    if not fin.any():
        return np.ones(z.shape, "f4")
    if not fin.all():
        z = np.where(fin, z, np.nanmedian(z[fin]))
    z = nd.gaussian_filter(z, 1.0)
    gy, gx = np.gradient(z, res)
    nxn, nyn, nzn = -gx, gy, np.ones_like(gx)
    nrm = np.sqrt(nxn ** 2 + nyn ** 2 + 1)
    a, h = math.radians(az), math.radians(alt)
    lx, ly, lz = math.sin(a) * math.cos(h), math.cos(a) * math.cos(h), math.sin(h)
    hs = (nxn * lx + nyn * ly + nzn * lz) / nrm / math.sin(h)
    return np.clip(0.35 + 0.65 * hs, 0.3, 1.5).astype("f4")
