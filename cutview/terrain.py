"""Tiled, view-dependent ground for the 3D view. Display only: heights and XY are never changed here.

* The field is cut into 128 m tiles. Each tile picks its own mesh step (0.4 / 0.8 / 2 / 4 m) and ortho image
  (10 cm / 20 cm from data/Field1_ortho_10cm.tif, or the 0.4 m copy) from how many metres one screen pixel
  covers at that tile. Close tiles get the 10 cm ortho on a 0.4 m mesh (the working-grid ditch surface),
  far tiles a light mesh. The whole field is never meshed at full resolution.
* Coarse tiles take the lowest ground in each cell so they never cover the brown lines or a finer tile.
  Every tile has a short skirt so there are no cracks where two levels meet.
* Layers (ortho, elevation colour, hillshade, puddles, cut wash, shape correction) are blended on the GPU.
  Opacity, on/off and colour-scale changes only set a number and redraw; nothing is rebuilt.
"""
from __future__ import annotations

import math
import time
from collections import OrderedDict

import numpy as np
import rasterio
from vtkmodules.vtkCommonCore import vtkPoints
from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkImageData, vtkPolyData
from vtkmodules.vtkRenderingCore import vtkActor, vtkPolyDataMapper, vtkTexture
from rasterio.windows import from_bounds
from scipy import ndimage as nd
from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray

TILE = 320                       # work cells per tile side (0.4 m cells -> 128 m)
STEPS = (1, 2, 5, 10)            # mesh steps in work cells (0.4, 0.8, 2, 4 m)
PX_PER_STEP = 6.0                # finest step whose cells are at most this many screen pixels wide... ->
VERT_BUDGET = 700_000            # ... unless the whole view would go over this many vertices
ORTHO_HI_MPP = 0.22              # metres per screen pixel below which a tile uses the 10 cm ortho
ORTHO_MID_MPP = 0.5              # ... and the 20 cm ortho below this
SKIRT_M = 0.6                    # skirt depth (m, before vertical exaggeration)
ORTHO_CACHE = 28                 # 10 / 20 cm ortho tiles kept in memory

FRAG = """
  vec2 t = tcoordVCVSOutput;
  vec2 dt = t * cvDS + cvDO;
  vec4 a = texture(cvStatic, dt);      // elevation 0..1, shape 0..1, shape ok, inside (1 / 0.5 / 0)
  vec4 b = texture(cvDyn, dt);         // hillshade / 1.5, cut wash, puddle
  vec3 o = texture(cvOrtho, t * cvOS + cvOO).rgb;
  vec3 img = vec3(0.62);
  img = mix(img, clamp(o * 1.15, 0.0, 1.0), cvOpO);
  img = mix(img, texture(cvCmapE, vec2(a.r, 0.5)).rgb, cvOpE * step(0.2, a.a));
  img = mix(img, texture(cvCmapS, vec2(a.g, 0.5)).rgb, cvOpS * a.b);
  img = img * (1.0 - cvOpH + cvOpH * b.r * 1.5);
  img = mix(img, vec3(0.15, 0.45, 0.95), cvOpP * smoothstep(0.42, 0.58, b.b));
  img = mix(img, vec3(0.55, 0.38, 0.21), cvOpW * b.g);
  if (a.a < 0.75) { img = img * 0.6; }
  if (a.a < 0.2) { img = img * 0.5 + 0.25; }
  gl_FragData[0] = vec4(clamp(img, 0.0, 1.0), 1.0);
"""
UNIFORMS = ("cvOpO", "cvOpE", "cvOpS", "cvOpH", "cvOpP", "cvOpW")
LAYER_UNIFORM = {"ortho": "cvOpO", "elev": "cvOpE", "shape": "cvOpS", "hillshade": "cvOpH",
                 "puddles": "cvOpP", "wash": "cvOpW"}


def make_texture(arr, mipmap=True, interpolate=True, repeat=False):
    """vtkTexture from an (h, w, c) uint8 array whose row 0 is NORTH (flipped for VTK)."""
    t = vtkTexture()
    set_texture(t, arr)
    t.SetInterpolate(interpolate)
    t.SetMipmap(mipmap)
    t.SetRepeat(repeat)
    t.SetEdgeClamp(True)
    t.SetColorModeToDirectScalars()
    return t


def set_texture(t, arr):
    arr = np.ascontiguousarray(np.asarray(arr, "u1")[::-1])
    h, w, c = arr.shape
    img = vtkImageData()
    img.SetDimensions(w, h, 1)
    va = numpy_to_vtk(arr.reshape(-1, c), deep=1)
    va.SetName("rgb")
    img.GetPointData().SetScalars(va)
    t.SetInputData(img)
    t.Modified()


def cmap_rgb(name):
    from matplotlib import colormaps
    return (colormaps[name](np.linspace(0, 1, 256))[None, :, :3] * 255).astype("u1")


class Tile:
    __slots__ = ("ti", "tj", "r0", "r1", "c0", "c1", "actor", "mapper", "step", "ortho", "nverts",
                 "zlo", "zhi", "has_data", "tex_static", "tex_dyn", "tex_ortho", "dirty_mesh")

    def __init__(self, ti, tj, r0, r1, c0, c1):
        self.ti, self.tj = ti, tj
        self.r0, self.r1, self.c0, self.c1 = r0, r1, c0, c1      # node cells, inclusive
        self.actor = self.mapper = None
        self.step = None
        self.ortho = None
        self.nverts = 0
        self.zlo = self.zhi = 0.0
        self.has_data = True
        self.tex_static = self.tex_dyn = self.tex_ortho = None
        self.dirty_mesh = False


class Terrain:
    def __init__(self, renderer, field, ox, oy, zref):
        self.ren = renderer
        self.f = field
        self.ox, self.oy, self.zref = ox, oy, zref
        self.ve = 1.0
        self.uniform = {u: 0.0 for u in UNIFORMS}
        self.cmapE = make_texture(cmap_rgb("turbo"), mipmap=False)
        self.cmapS = make_texture(cmap_rgb("RdBu"), mipmap=False)
        self._ortho_cache = OrderedDict()
        # sharp ortho levels only where the photo really is finer than the work grid
        ores = field.ortho_res if field.has_ortho else None
        self.ortho_hi_res = max(0.1, ores) if ores else None
        self.ortho_mid_res = max(0.2, 2 * ores) if ores else None
        self.ortho_levels = ores is not None and ores < field.grid.res * 0.9
        self._faces_cache = {}
        G = field.grid
        self.tiles = {}
        for ti in range(0, -(-(G.ny - 1) // TILE)):
            for tj in range(0, -(-(G.nx - 1) // TILE)):
                r0, c0 = ti * TILE, tj * TILE
                r1, c1 = min(r0 + TILE, G.ny - 1), min(c0 + TILE, G.nx - 1)
                if r1 <= r0 or c1 <= c0:
                    continue
                blk = field.static[r0:r1 + 1, c0:c1 + 1, 3]
                if not blk.any():
                    continue
                t = Tile(ti, tj, r0, r1, c0, c1)
                g = field.ground[r0:r1 + 1, c0:c1 + 1]
                t.zlo, t.zhi = float(np.nanmin(g)) - 3.0, float(np.nanmax(g)) + 0.5
                self.tiles[(ti, tj)] = t
        self.last_key = None
        self.stats = {}

    # ------------------------------------------------------------------ uniforms (instant layer changes)
    def set_layer(self, key, opacity):
        u = LAYER_UNIFORM.get(key)
        if u is None:
            return
        self.uniform[u] = float(opacity)
        for t in self.tiles.values():
            if t.actor is not None:
                t.actor.GetShaderProperty().GetFragmentCustomUniforms().SetUniformf(u, float(opacity))

    def set_elev_cmap(self, name):
        set_texture(self.cmapE, cmap_rgb(name))

    def set_ve(self, ve):
        self.ve = ve
        for t in self.tiles.values():
            if t.actor is not None:
                t.actor.SetScale(1, 1, ve)

    # ------------------------------------------------------------------ geometry
    def _nodes(self, t, step):
        rows = np.arange(t.r0, t.r1, step)
        rows = np.r_[rows, t.r1]
        cols = np.arange(t.c0, t.c1, step)
        cols = np.r_[cols, t.c1]
        return rows, cols

    def _z(self, t, step, rows, cols):
        f = self.f
        if step == 1:
            return f.newz[t.r0:t.r1 + 1, t.c0:t.c1 + 1]
        h = step // 2 + 1
        a0, a1 = max(t.r0 - h, 0), min(t.r1 + h + 1, f.grid.ny)
        b0, b1 = max(t.c0 - h, 0), min(t.c1 + h + 1, f.grid.nx)
        blk = f.newz[a0:a1, b0:b1]
        big = np.where(np.isfinite(blk), blk, np.inf)
        mn = nd.minimum_filter(big, size=step + 1, mode="nearest")
        z = mn[(rows - a0)[:, None], (cols - b0)[None, :]]
        return np.where(np.isfinite(z), z, np.nan)

    def _faces(self, ny, nx, valid):
        """Quads (as two triangles) where all four nodes are valid, plus a skirt along the tile border."""
        a = (np.arange(ny - 1)[:, None] * nx + np.arange(nx - 1)[None, :]).ravel()
        q = np.c_[a, a + 1, a + nx + 1, a + nx]
        ok = valid.ravel()[q].all(axis=1)
        q = q[ok]
        tris = np.vstack([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
        # skirt: border ring nodes, duplicated below (indices ny*nx + k)
        ring = np.r_[np.arange(nx), (np.arange(1, ny) * nx + nx - 1), (ny - 1) * nx + np.arange(nx - 2, -1, -1),
                     np.arange(ny - 2, 0, -1) * nx]
        a, b = ring, np.roll(ring, -1)
        k = np.arange(len(ring))
        good = valid.ravel()[a] & valid.ravel()[b]
        base = ny * nx
        sk = np.c_[a, b, base + np.roll(k, -1), base + k][good]
        skt = np.vstack([sk[:, [0, 1, 2]], sk[:, [0, 2, 3]]])
        return np.vstack([tris, skt]), ring

    def _mesh(self, t, step):
        f = self.f
        G = f.grid
        rows, cols = self._nodes(t, step)
        z = self._z(t, step, rows, cols)
        if step == 1:
            z = np.asarray(z)
        valid = np.isfinite(z)
        if not valid.any():
            return None, 0
        ny, nx = len(rows), len(cols)
        X = (G.x0 + (cols + 0.5) * G.res) - self.ox
        Y = (G.y0 - (rows + 0.5) * G.res) - self.oy
        XX = np.broadcast_to(X[None, :], (ny, nx))
        YY = np.broadcast_to(Y[:, None], (ny, nx))
        Z = np.where(valid, z - self.zref, 0.0)
        tri, ring = self._faces(ny, nx, valid)
        pts = np.c_[XX.ravel(), YY.ravel(), Z.ravel()]
        pts = np.vstack([pts, pts[ring] - [0, 0, SKIRT_M]])
        # texture coordinates: 0..1 over the tile's node extent, v = 0 at the south edge
        u = (cols - t.c0) / max(t.c1 - t.c0, 1)
        v = (t.r1 - rows) / max(t.r1 - t.r0, 1)
        tc = np.c_[np.broadcast_to(u[None, :], (ny, nx)).ravel(), np.broadcast_to(v[:, None], (ny, nx)).ravel()]
        tc = np.vstack([tc, tc[ring]])
        pd = vtkPolyData()
        vp = vtkPoints()
        vp.SetData(numpy_to_vtk(pts.astype("f4"), deep=1))
        pd.SetPoints(vp)
        cells = vtkCellArray()
        offs = np.arange(0, 3 * len(tri) + 1, 3, dtype=np.int64)
        cells.SetData(numpy_to_vtkIdTypeArray(offs, deep=1),
                      numpy_to_vtkIdTypeArray(tri.astype(np.int64).ravel(), deep=1))
        pd.SetPolys(cells)
        tca = numpy_to_vtk(tc.astype("f4"), deep=1)
        tca.SetName("tc")
        pd.GetPointData().SetTCoords(tca)
        return pd, len(pts)

    # ------------------------------------------------------------------ textures
    def _ortho_img(self, t, kind):
        """(image north-up, geographic extent (x0, x1, ys, yn)) for this tile's ortho at 'hi' / 'mid' / 'lo'."""
        f = self.f
        G = f.grid
        if kind == "lo":
            img = f.ortho[t.r0:t.r1 + 1, t.c0:t.c1 + 1]
            x0 = G.x0 + t.c0 * G.res
            yn = G.y0 - t.r0 * G.res
            return img, (x0, x0 + (t.c1 - t.c0 + 1) * G.res, yn - (t.r1 - t.r0 + 1) * G.res, yn)
        key = (t.ti, t.tj, kind)
        if key in self._ortho_cache:
            self._ortho_cache.move_to_end(key)
            return self._ortho_cache[key]
        res = self.ortho_hi_res if kind == "hi" else self.ortho_mid_res
        x0 = G.x0 + t.c0 * G.res
        yn = G.y0 - t.r0 * G.res
        x1 = G.x0 + (t.c1 + 1) * G.res
        ys = G.y0 - (t.r1 + 1) * G.res
        shape = (int(round((yn - ys) / res)), int(round((x1 - x0) / res)))
        a = f.read_ortho(x0, ys, x1, yn, shape)
        out = (a, (x0, x1, ys, yn))
        self._ortho_cache[key] = out
        while len(self._ortho_cache) > ORTHO_CACHE:
            self._ortho_cache.popitem(last=False)
        return out

    def _set_ortho(self, t, kind):
        f = self.f
        G = f.grid
        img, (x0, x1, ys, yn) = self._ortho_img(t, kind)
        if t.tex_ortho is None:
            t.tex_ortho = make_texture(img)
            t.actor.GetProperty().SetTexture("cvOrtho", t.tex_ortho)
        else:
            set_texture(t.tex_ortho, img)
        # oblique close-ups: anisotropic filtering keeps the 10 / 20 cm ortho crisp (about +5 % frame time)
        t.tex_ortho.SetMaximumAnisotropicFiltering(4.0 if kind != "lo" else 1.0)
        # node extent of the tile (cell centres)
        nx0 = G.x0 + (t.c0 + 0.5) * G.res
        nx1 = G.x0 + (t.c1 + 0.5) * G.res
        nys = G.y0 - (t.r1 + 0.5) * G.res
        nyn = G.y0 - (t.r0 + 0.5) * G.res
        u = t.actor.GetShaderProperty().GetFragmentCustomUniforms()
        u.SetUniform2f("cvOS", [(nx1 - nx0) / (x1 - x0), (nyn - nys) / (yn - ys)])
        u.SetUniform2f("cvOO", [(nx0 - x0) / (x1 - x0), (nys - ys) / (yn - ys)])
        t.ortho = kind

    def _dyn(self, t):
        return self.f.dyn[t.r0:t.r1 + 1, t.c0:t.c1 + 1]

    def _create_actor(self, t):
        f = self.f
        t.mapper = vtkPolyDataMapper()
        t.mapper.ScalarVisibilityOff()
        t.actor = vtkActor()
        t.actor.SetMapper(t.mapper)
        t.actor.SetScale(1, 1, self.ve)
        t.actor.PickableOff()
        p = t.actor.GetProperty()
        p.LightingOff()
        t.tex_static = make_texture(f.static[t.r0:t.r1 + 1, t.c0:t.c1 + 1])
        t.tex_dyn = make_texture(self._dyn(t))
        p.SetTexture("cvStatic", t.tex_static)
        p.SetTexture("cvDyn", t.tex_dyn)
        p.SetTexture("cvCmapE", self.cmapE)
        p.SetTexture("cvCmapS", self.cmapS)
        sp = t.actor.GetShaderProperty()
        sp.AddFragmentShaderReplacement("//VTK::TCoord::Impl", True, FRAG, False)
        u = sp.GetFragmentCustomUniforms()
        ny, nx = t.r1 - t.r0 + 1, t.c1 - t.c0 + 1
        u.SetUniform2f("cvDS", [(nx - 1) / nx, (ny - 1) / ny])
        u.SetUniform2f("cvDO", [0.5 / nx, 0.5 / ny])
        for k, v in self.uniform.items():
            u.SetUniformf(k, v)
        self.ren.AddActor(t.actor)

    def _apply(self, t, step, ortho):
        """Bring tile t to (step, ortho). Returns True if anything was built."""
        did = False
        if t.actor is None:
            self._create_actor(t)
        if step != t.step or t.dirty_mesh:
            pd, n = self._mesh(t, step)
            if pd is None:
                t.has_data = False
                t.actor.VisibilityOff()
                t.step = step
                return True
            t.mapper.SetInputData(pd)
            t.step, t.nverts, t.dirty_mesh = step, n, False
            did = True
        if ortho != t.ortho:
            self._set_ortho(t, ortho)
            did = True
        return did

    # ------------------------------------------------------------------ level of detail
    def _view(self):
        cam = self.ren.GetActiveCamera()
        w, h = self.ren.GetSize()
        h = max(h, 1)
        planes = [0.0] * 24
        cam.GetFrustumPlanes(w / h, planes)
        planes = np.array(planes).reshape(6, 4)
        return cam, w, h, planes

    def desired(self):
        """{tile: (step, ortho)} for the current camera."""
        cam, w, h, planes = self._view()
        par = bool(cam.GetParallelProjection())
        pos = np.array(cam.GetPosition())
        va = math.radians(cam.GetViewAngle())
        G = self.f.grid
        info = []
        for t in self.tiles.values():
            if not t.has_data:
                continue
            xa = G.x0 + (t.c0 + 0.5) * G.res - self.ox
            xb = G.x0 + (t.c1 + 0.5) * G.res - self.ox
            yb = G.y0 - (t.r0 + 0.5) * G.res - self.oy
            ya = G.y0 - (t.r1 + 0.5) * G.res - self.oy
            za, zb = (t.zlo - self.zref) * self.ve, (t.zhi - self.zref) * self.ve
            lo = np.array([xa, ya, za])
            hi = np.array([xb, yb, zb])
            # frustum test (box completely outside one plane -> not seen)
            inside = True
            for pl in planes:
                n = pl[:3]
                pv_ = np.where(n >= 0, hi, lo)
                if n @ pv_ + pl[3] < 0:
                    inside = False
                    break
            if par:
                mpp = 2 * cam.GetParallelScale() / h
            else:
                q = np.clip(pos, lo, hi)
                dist = max(float(np.linalg.norm(pos - q)), 1.0)
                mpp = dist * 2 * math.tan(va / 2) / h
            info.append((t, inside, mpp))
        px = PX_PER_STEP
        for _ in range(6):
            want = {}
            total = 0
            for t, inside, mpp in info:
                if not inside:
                    step, ortho = STEPS[-1], "lo"
                else:
                    step = STEPS[0]
                    for s in STEPS:
                        if s * self.f.grid.res / mpp <= px:
                            step = s
                    ortho = "hi" if mpp < ORTHO_HI_MPP else ("mid" if mpp < ORTHO_MID_MPP else "lo")
                    if not self.ortho_levels:
                        ortho = "lo"
                    elif ortho == "hi" and self.ortho_hi_res >= self.ortho_mid_res * 0.99:
                        ortho = "mid"
                want[t] = (step, ortho)
                n = (t.r1 - t.r0) // step + 2
                m = (t.c1 - t.c0) // step + 2
                total += n * m if inside else 0
            if total <= VERT_BUDGET:
                break
            px *= 1.5
        self.stats = dict(px=px, est_verts=total)
        return want

    def update(self, time_budget=None):
        """Bring tiles toward the wanted level, near tiles first.
        Returns (done, changed): done = nothing left to do, changed = something was rebuilt."""
        t0 = time.time()
        want = self.desired()
        cam = self.ren.GetActiveCamera()
        pos = np.array(cam.GetFocalPoint())
        G = self.f.grid

        def prio(item):
            t, (step, ortho) = item
            cx = G.x0 + (t.c0 + t.c1) / 2 * G.res - self.ox
            cy = G.y0 - (t.r0 + t.r1) / 2 * G.res - self.oy
            return (step, math.hypot(cx - pos[0], cy - pos[1]))

        todo = [(t, w) for t, w in want.items() if (t.step, t.ortho) != w or t.dirty_mesh or t.actor is None]
        todo.sort(key=prio)
        changed = False
        for t, (step, ortho) in todo:
            changed |= self._apply(t, step, ortho)
            if time_budget is not None and time.time() - t0 > time_budget:
                return False, changed
        return True, changed

    def refresh_boxes(self, boxes):
        """Ground / ditches changed inside these work-grid boxes: update hillshade + wash, re-mesh."""
        for t in self.tiles.values():
            for (r0, r1, c0, c1) in boxes:
                if r0 <= t.r1 and r1 > t.r0 and c0 <= t.c1 and c1 > t.c0:
                    if t.actor is not None:
                        set_texture(t.tex_dyn, self._dyn(t))
                        pd, n = self._mesh(t, t.step) if t.step else (None, 0)
                        if pd is not None:
                            t.mapper.SetInputData(pd)
                            t.nverts = n
                    break

    def refresh_dyn(self, boxes):
        """Only the puddles / wash / hillshade textures changed (no mesh change)."""
        for t in self.tiles.values():
            if t.actor is None:
                continue
            for (r0, r1, c0, c1) in boxes:
                if r0 <= t.r1 and r1 > t.r0 and c0 <= t.c1 and c1 > t.c0:
                    set_texture(t.tex_dyn, self._dyn(t))
                    break

    def counts(self):
        out = {"tiles": 0, "verts": 0}
        for t in self.tiles.values():
            if t.actor is None or not t.has_data:
                continue
            out["tiles"] += 1
            out["verts"] += t.nverts
            k = f"mesh {t.step * self.f.grid.res:.1f} m"
            out[k] = out.get(k, 0) + 1
            k = {"hi": "ortho 10 cm", "mid": "ortho 20 cm", "lo": "ortho 40 cm"}[t.ortho]
            out[k] = out.get(k, 0) + 1
        return out
