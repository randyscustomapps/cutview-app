"""Ditch math for Cutview (pure numpy, no GUI).

Trapezoid surface ditch, WM-Drain-like settings:
  * flat bottom of scraper width (default 8 ft), centred on the centreline, at the design invert
  * side slopes at `slope_deg` from horizontal (default 10 deg, about 5.7:1) up until they meet ground
  * cut only: new surface = min(ground, ditch surface). Never filled above ground.
  * design invert falls at least `min_grade_pct` (default 0.1 %) the whole way, first click -> last click
  * min / optimal / max depth below ground: app starting values only (not from a tractor)

All lengths here are metres internally; the UI shows feet (m x 3.28084) and yd3 (m3 x 1.30795).
Heights are native RTK WGS84 ellipsoidal metres. Nothing here shifts heights or XY.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict

import numpy as np
from scipy import ndimage as nd
from scipy.optimize import isotonic_regression

M2FT = 3.28084                 # feet per metre (the only conversion used for heights)
FT2M = 1.0 / M2FT
M3_TO_YD3 = 1.0 / 0.764554857984   # = 1.30795 cubic yards per cubic metre


@dataclass
class DitchSettings:
    """Per-ditch settings. Defaults are Cutview app starting values (bottom/slope/grade match the plan)."""
    bottom_ft: float = 8.0          # scraper bottom width
    slope_deg: float = 10.0         # side slope, degrees from horizontal
    min_grade_pct: float = 0.1      # minimum cut grade
    min_depth_ft: float = 0.33      # app starting value (plan used 0.10 m)
    opt_depth_ft: float = 0.5       # app starting value
    max_depth_ft: float = 3.0       # app starting value: caps the cut where the grade allows

    def copy(self) -> "DitchSettings":
        return DitchSettings(**asdict(self))

    @property
    def half_bottom_m(self) -> float:
        return 0.5 * self.bottom_ft * FT2M

    @property
    def tan(self) -> float:
        return math.tan(math.radians(self.slope_deg))

    @property
    def grade(self) -> float:
        return self.min_grade_pct / 100.0

    def validate(self) -> "DitchSettings":
        s = self.copy()
        s.bottom_ft = max(0.5, s.bottom_ft)
        s.slope_deg = min(max(1.0, s.slope_deg), 60.0)
        s.min_grade_pct = max(0.0, s.min_grade_pct)
        s.min_depth_ft = max(0.0, s.min_depth_ft)
        s.opt_depth_ft = max(s.min_depth_ft, s.opt_depth_ft)
        s.max_depth_ft = max(s.opt_depth_ft, s.max_depth_ft)
        return s


@dataclass
class Grid:
    """Regular north-up grid. Row 0 is the north edge. x0/y0 = top-left corner (not cell centre)."""
    x0: float
    y0: float
    res: float
    nx: int
    ny: int

    def xs(self, c0=0, c1=None):
        c1 = self.nx if c1 is None else c1
        return self.x0 + (np.arange(c0, c1) + 0.5) * self.res

    def ys(self, r0=0, r1=None):
        r1 = self.ny if r1 is None else r1
        return self.y0 - (np.arange(r0, r1) + 0.5) * self.res

    def frac_rc(self, x, y):
        """Fractional (row, col) of points, centre-based (cell centre = integer)."""
        return (self.y0 - np.asarray(y)) / self.res - 0.5, (np.asarray(x) - self.x0) / self.res - 0.5

    def bbox_rc(self, xmin, xmax, ymin, ymax, pad=0.0):
        c0 = max(int(math.floor((xmin - pad - self.x0) / self.res)), 0)
        c1 = min(int(math.ceil((xmax + pad - self.x0) / self.res)) + 1, self.nx)
        r0 = max(int(math.floor((self.y0 - ymax - pad) / self.res)), 0)
        r1 = min(int(math.ceil((self.y0 - ymin + pad) / self.res)) + 1, self.ny)
        return r0, r1, c0, c1


def sample(grid: Grid, arr, x, y, order=1):
    """Sample `arr` (on `grid`) at points. NaN-aware bilinear: NaN only where all four neighbours are NaN.

    Gathers only the four neighbours of each point (no window copy), so it is cheap on the full field grid.
    Points outside the grid take the nearest edge cell (same as mode='nearest')."""
    r, c = grid.frac_rc(x, y)
    r = np.atleast_1d(np.asarray(r, dtype="f8"))
    c = np.atleast_1d(np.asarray(c, dtype="f8"))
    if r.size == 0:
        return np.zeros(0)
    a = np.asarray(arr)
    H, W = a.shape
    r = np.clip(r, 0, H - 1)
    c = np.clip(c, 0, W - 1)
    if order == 0:
        return a[np.rint(r).astype(int), np.rint(c).astype(int)].astype("f8")
    r0 = np.minimum(np.floor(r).astype(int), max(H - 2, 0))
    c0 = np.minimum(np.floor(c).astype(int), max(W - 2, 0))
    r1 = np.minimum(r0 + 1, H - 1)
    c1 = np.minimum(c0 + 1, W - 1)
    fr, fc = r - r0, c - c0
    out = np.zeros(r.shape)
    wsum = np.zeros(r.shape)
    for rr, cc, w in ((r0, c0, (1 - fr) * (1 - fc)), (r0, c1, (1 - fr) * fc),
                      (r1, c0, fr * (1 - fc)), (r1, c1, fr * fc)):
        v = a[rr, cc].astype("f8")
        ok = np.isfinite(v) & (w > 0)
        out += np.where(ok, v, 0.0) * np.where(ok, w, 0.0)
        wsum += np.where(ok, w, 0.0)
    res = np.full(r.shape, np.nan)
    good = wsum > 1e-9
    res[good] = out[good] / wsum[good]
    return res


def sample_nearest(grid: Grid, arr, x, y):
    r, c = grid.frac_rc(x, y)
    ri = np.clip(np.rint(r).astype(int), 0, grid.ny - 1)
    ci = np.clip(np.rint(c).astype(int), 0, grid.nx - 1)
    return np.asarray(arr)[ri, ci]


# ------------------------------------------------------------------ centreline
def polyline_s(verts):
    v = np.asarray(verts, dtype="f8")
    seg = np.hypot(*np.diff(v, axis=0).T) if len(v) > 1 else np.zeros(0)
    return np.r_[0.0, np.cumsum(seg)]


def stations(verts, step=0.5):
    """Evenly spaced stations along the polyline: x, y, s (metres from first click)."""
    v = np.asarray(verts, dtype="f8")
    s_v = polyline_s(v)
    L = float(s_v[-1])
    n = max(int(math.ceil(L / step)) + 1, 2)
    s = np.linspace(0.0, L, n)
    return np.interp(s, s_v, v[:, 0]), np.interp(s, s_v, v[:, 1]), s


def smooth_profile(z, s, sigma_m=1.0):
    """Light 1-D gaussian smoothing of a ground profile (removes crop-row / noise wiggles for design)."""
    if len(z) < 3:
        return np.asarray(z, dtype="f8")
    ds = max(float(np.median(np.diff(s))), 1e-6)
    z = np.asarray(z, dtype="f8")
    fin = np.isfinite(z)
    if not fin.any():
        return z
    zf = np.where(fin, z, np.interp(s, s[fin], z[fin]))
    return nd.gaussian_filter1d(zf, sigma_m / ds, mode="nearest")


def design_invert(s, zg, st: DitchSettings):
    """Design bottom (invert) elevations along the ditch, flowing from s=0 (first click) to the end.

    Priority (WM-Drain-like, cut only):
      1. never flatter than the minimum grade (hard rule)
      2. at least `min depth` below ground everywhere (hard)
      3. no deeper than `max depth`, where rules 1-2 allow it (reported if not)
      4. as close as possible to `optimal depth` (least squares) otherwise
    Returns (invert, too_deep_mask).
    """
    s = np.asarray(s, dtype="f8")
    zg = np.asarray(zg, dtype="f8")
    st = st.validate()
    G = st.grade
    dmin, dopt, dmax = st.min_depth_ft * FT2M, st.opt_depth_ft * FT2M, st.max_depth_ft * FT2M
    # u = invert + G*s ; "falls at least G" <=> u never increases
    t = zg - dopt + G * s
    hi = zg - dmin + G * s
    lo = zg - dmax + G * s
    u = isotonic_regression(t, increasing=False).x
    hi_eff = np.minimum.accumulate(hi)
    u = np.minimum(u, hi_eff)
    lo_eff = np.maximum.accumulate(lo[::-1])[::-1]
    u = np.maximum(u, np.minimum(lo_eff, hi_eff))
    inv = u - G * s
    too_deep = (zg - inv) > dmax + 1e-6
    return inv, too_deep


def design_invert_outlet(s, zg, st: DitchSettings, end_z=None, ramp_m=0.0):
    """Like design_invert, but the ditch must END at the bottom of the ditch/drain it joins (`end_z`).

    * never below that bottom: every station stays at least min grade above it (invert falls the whole way)
    * meets it: the last station is exactly end_z. If the normal design ends higher, the last `ramp_m`
      (inside the other ditch's cut) drops straight to it, which is still steeper than min grade.
    * cut only (the surface is min(ground, ditch), so a shallow stretch is simply not cut)
    If the ground is too low somewhere to keep min depth AND drain to that bottom at min grade, the outlet
    wins and those stations are returned in `too_shallow` so the UI can say so.
    Returns (invert, too_deep, too_shallow).
    """
    inv, too_deep = design_invert(s, zg, st)
    s = np.asarray(s, dtype="f8")
    zg = np.asarray(zg, dtype="f8")
    no = np.zeros(len(s), bool)
    if end_z is None or len(s) < 2:
        return inv, too_deep, no
    st = st.validate()
    G = st.grade
    floor = end_z + G * (s[-1] - s)            # lowest allowed invert: min grade down to the outlet bottom
    inv = np.maximum(inv, floor)
    if inv[-1] > end_z + 1e-9:
        L = min(max(ramp_m, 1.0), 0.5 * float(s[-1]))
        a = int(np.searchsorted(s, s[-1] - L))
        a = min(max(a, 0), len(s) - 2)
        ramp = inv[a] + (end_z - inv[a]) * (s - s[a]) / max(s[-1] - s[a], 1e-9)
        inv[a:] = np.minimum(inv[a:], ramp[a:])
    inv[-1] = end_z
    inv = np.minimum.accumulate(inv)           # keep falling (numerical safety)
    too_shallow = (zg - inv) < st.min_depth_ft * FT2M - 1e-6
    too_shallow[-1] = False
    too_deep = (zg - inv) > st.max_depth_ft * FT2M + 1e-6
    return inv, too_deep, too_shallow


def clean_plan_invert(inv_sampled, s, start_z=None, end_z=None, min_grade=0.001):
    """Plan inverts read back from the burned plan DTM. Where the line runs into a deeper ditch at its
    end, the burned surface shows the other ditch; replace that tail with the plan grade to the table end."""
    inv = np.minimum.accumulate(np.asarray(inv_sampled, dtype="f8"))
    if end_z is not None:
        bad = inv < end_z - 0.002
        if bad.any():
            k = int(np.argmax(bad))           # first station that is too low
            k0 = max(k - 1, 0)
            z0 = inv[k0]
            L = s[-1] - s[k0]
            g = max((z0 - end_z) / L, min_grade) if L > 0 else min_grade
            inv[k0:] = z0 - g * (s[k0:] - s[k0])
    return inv


# ------------------------------------------------------------------ trapezoid surface
def corridor_radius(st: DitchSettings, max_cut_m: float, extra=0.6):
    return st.half_bottom_m + (max(max_cut_m, 0.0) + extra) / st.tan


def ditch_surface(grid: Grid, verts, s_st, inv_st, st: DitchSettings, R: float, max_seg=20.0, s_verts=None):
    """Trapezoid ditch surface on `grid` cells near the centreline.

    surface = invert(s) + max(0, d - half_bottom) * tan(slope), min over all segments (swept union).
    Returns (r0, r1, c0, c1, surf) with surf = +inf where the ditch does not reach.
    """
    v = np.asarray(verts, dtype="f8")
    sv0 = polyline_s(v) if s_verts is None else np.asarray(s_verts, dtype="f8")
    # split long segments so each bounding box stays small (geometry is unchanged)
    pts = [v[0]]
    sv = [sv0[0]]
    for k, (a, b) in enumerate(zip(v[:-1], v[1:])):
        L = float(np.hypot(*(b - a)))
        n = max(int(math.ceil(L / max_seg)), 1)
        for j in range(1, n + 1):
            pts.append(a + (b - a) * j / n)
            sv.append(sv0[k] + (sv0[k + 1] - sv0[k]) * j / n)
    v = np.array(pts)
    s_v = np.array(sv)
    HB, TAN = st.half_bottom_m, st.tan
    r0, r1, c0, c1 = grid.bbox_rc(v[:, 0].min(), v[:, 0].max(), v[:, 1].min(), v[:, 1].max(), pad=R + grid.res)
    surf = np.full((max(r1 - r0, 0), max(c1 - c0, 0)), np.inf, dtype="f8")
    if surf.size == 0:
        return r0, r1, c0, c1, surf
    for k in range(len(v) - 1):
        A, B = v[k], v[k + 1]
        rr0, rr1, cc0, cc1 = grid.bbox_rc(min(A[0], B[0]), max(A[0], B[0]), min(A[1], B[1]), max(A[1], B[1]), pad=R + grid.res)
        if rr1 <= rr0 or cc1 <= cc0:
            continue
        X = grid.xs(cc0, cc1)[None, :]
        Y = grid.ys(rr0, rr1)[:, None]
        AB = B - A
        L2 = float(AB @ AB)
        if L2 < 1e-12:
            t = np.zeros(np.broadcast(X, Y).shape)
        else:
            t = np.clip(((X - A[0]) * AB[0] + (Y - A[1]) * AB[1]) / L2, 0.0, 1.0)
        px = A[0] + t * AB[0]
        py = A[1] + t * AB[1]
        d = np.hypot(X - px, Y - py)
        sz = np.interp(s_v[k] + t * (s_v[k + 1] - s_v[k]), s_st, inv_st)
        z = sz + np.maximum(0.0, d - HB) * TAN
        z = np.where(d <= R, z, np.inf)
        sub = surf[rr0 - r0:rr1 - r0, cc0 - c0:cc1 - c0]
        np.minimum(sub, z, out=sub)
    return r0, r1, c0, c1, surf


def cut_depth(ground, surf):
    """Cut = ground - min(ground, surf) >= 0. Never fills."""
    g = np.asarray(ground, dtype="f8")
    new = np.minimum(g, surf)
    c = g - new
    return np.where(np.isfinite(c), c, 0.0)


def volume_m3(ground, surf, cell_area):
    return float(cut_depth(ground, surf).sum() * cell_area)


def m3_to_yd3(v):
    return v * M3_TO_YD3


def top_width_m(st: DitchSettings, cut_m):
    return 2 * st.half_bottom_m + 2 * max(cut_m, 0.0) / st.tan


# ------------------------------------------------------------------ lines
def unit_normals(x, y, win=21):
    tx = np.gradient(nd.uniform_filter1d(np.asarray(x, "f8"), win, mode="nearest"))
    ty = np.gradient(nd.uniform_filter1d(np.asarray(y, "f8"), win, mode="nearest"))
    L = np.hypot(tx, ty)
    L[L == 0] = 1
    return -ty / L, tx / L


def runs(mask, min_len=2):
    out = []
    n = len(mask)
    i = 0
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            if j - i >= min_len:
                out.append((i, j))
            i = j
        else:
            i += 1
    return out


def bottom_edge_lines(x, y, inv, st: DitchSettings, ground_at, union_at, step_m=0.5, min_run_m=1.5):
    """Dark-brown scraper bottom edges: +-half bottom off the centreline at the design invert,
    kept only where that invert is really the cut surface (ground above it, no deeper ditch there)."""
    nxv, nyv = unit_normals(x, y, win=max(3, int(round(5.0 / step_m)) | 1))
    out = []
    HB = st.half_bottom_m
    for sgn in (-1, 1):
        ex = x + sgn * HB * nxv
        ey = y + sgn * HB * nyv
        zg = ground_at(ex, ey)
        zu = union_at(ex, ey)
        ok = np.isfinite(zg) & (zg - inv > 0.03) & (zu >= inv - 0.03)
        for a, b in runs(ok, max(2, int(min_run_m / step_m))):
            out.append(np.c_[ex[a:b], ey[a:b], inv[a:b]])
    return out


def summarize(s, zg, inv, st: DitchSettings, vol_m3, too_deep=None):
    """Numbers for the UI (feet / % / yd3)."""
    L = float(s[-1]) if len(s) else 0.0
    cut = np.maximum(0.0, np.asarray(zg) - np.asarray(inv))
    cut = np.where(np.isfinite(cut), cut, 0.0)
    ds = np.diff(s)
    g = -np.diff(inv) / np.maximum(ds, 1e-9) if len(s) > 1 else np.zeros(1)
    k = int(np.argmax(cut)) if len(cut) else 0
    mc = float(cut.max()) if len(cut) else 0.0
    return dict(
        length_ft=L * M2FT,
        fall_ft=float(inv[0] - inv[-1]) * M2FT if len(inv) else 0.0,
        grade_avg_pct=float((inv[0] - inv[-1]) / L * 100) if L > 0 else 0.0,
        grade_min_pct=float(g.min() * 100) if len(g) else 0.0,
        max_cut_ft=mc * M2FT,
        max_cut_at_ft=float(s[k]) * M2FT if len(s) else 0.0,
        avg_cut_ft=float(cut.mean()) * M2FT if len(cut) else 0.0,
        top_width_max_ft=top_width_m(st, mc) * M2FT,
        volume_yd3=m3_to_yd3(vol_m3),
        outlet_depth_ft=float(cut[-1]) * M2FT if len(cut) else 0.0,
        too_deep_ft=float(np.sum(ds[np.asarray(too_deep)[1:]])) * M2FT if too_deep is not None and len(s) > 1 else 0.0,
        uphill=bool(len(zg) > 4 and np.nanmean(zg[-3:]) > np.nanmean(zg[:3]) + 0.05),
    )


# ------------------------------------------------------------------ drag the line ("close but not quite")
def project_on_path(verts, x, y):
    """(distance along the path, distance off it) of the point nearest (x, y) on the polyline."""
    v = np.asarray(verts, dtype="f8")
    s_v = polyline_s(v)
    best = (0.0, float("inf"))
    for k in range(len(v) - 1):
        A, B = v[k], v[k + 1]
        AB = B - A
        L2 = float(AB @ AB)
        t = 0.0 if L2 < 1e-12 else float(np.clip(((x - A[0]) * AB[0] + (y - A[1]) * AB[1]) / L2, 0, 1))
        q = A + t * AB
        dd = math.hypot(x - q[0], y - q[1])
        if dd < best[1]:
            best = (float(s_v[k] + t * (s_v[k + 1] - s_v[k])), dd)
    return best


def drag_radius(length_m):
    """How far along the line a drag reaches each way (a stretch, not one dot)."""
    return float(np.clip(0.3 * length_m, 15.0, 150.0))


def drag_path(verts, grab_xy, delta, mode="stretch", radius=None):
    """Move a ditch path by dragging its line.

    mode 'whole': the whole line moves by `delta`.
    mode 'stretch': the point grabbed moves by `delta`; the line on each side follows less and less (smooth
    cosine fall-off over `radius` metres along the line), so a stretch bends over instead of one dot.
    Returns (new_verts, weight_at_last_point). Extra points are added only where the line bends and are
    thinned again, so the path stays easy to edit."""
    v = np.asarray(verts, dtype="f8")
    delta = np.asarray(delta, dtype="f8")
    if mode == "whole" or len(v) < 2:
        return v + delta, 1.0
    s_v = polyline_s(v)
    L = float(s_v[-1])
    sg, _ = project_on_path(v, *grab_xy)
    R = radius or drag_radius(L)
    dense = np.arange(sg - R, sg + R + 1e-9, R / 6.0)
    s_all = np.unique(np.r_[s_v, sg, dense[(dense > 0) & (dense < L)]])
    pts = np.c_[np.interp(s_all, s_v, v[:, 0]), np.interp(s_all, s_v, v[:, 1])]
    w = 0.5 * (1 + np.cos(np.pi * np.clip(np.abs(s_all - sg) / R, 0, 1)))
    pts = pts + w[:, None] * delta[None, :]
    keep = np.isin(s_all, s_v) | (w > 0)
    pts, w = pts[keep], w[keep]
    from shapely.geometry import LineString
    simp = np.array(LineString(pts).simplify(0.05).coords)
    return simp, float(w[-1])
