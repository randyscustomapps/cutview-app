"""Suggest ditch - least dirt. Worked out by Cutview.

In plain words:
  1. Take the puddles at the CURRENT Min depth / Min puddle size sliders, on the current ground with every
     ditch on the map cut in (so a puddle the plan ditches already drain is not suggested again).
  2. For each puddle that still holds water (biggest first), start at its lowest spot.
  3. On a coarse grid (about 2 m), find the cheapest way out to a valid outlet: an existing drain, a ditch
     already on the map (plan, his own, or a suggestion just made), or the field edge where the ground
     outside is lower. "Cheapest" = the dirt a scraper ditch would move: at each spot, how far the ground
     sticks up above a bottom that starts under the puddle and falls at the min grade, times the trapezoid
     cross-section (scraper width + 10 degree sides). So it follows lows and gaps instead of crossing high
     ground. A few routes are tried (cheapest route to each kind of outlet, a variant that avoids going
     deeper than max depth, and straight lines).
  4. Each route is then worked out with the REAL ditch math (same as a ditch he draws: min grade kept,
     cut only / never filled, bottom meets the drain or ditch it joins and never sits below it). The route
     with the least cut volume (yd3) wins.
  5. Puddles touching an existing drain are skipped (the water is already at the drain; no ditch needed).
"""
from __future__ import annotations

import math
import time

import numpy as np
from rasterio import features
from scipy import ndimage as nd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from shapely.geometry import LineString, Point

from . import ditch as D
from . import hydro
from .puddles import filter_puddles, EIGHT

STEP_M = 2.0            # coarse search grid
MAX_VERTS = 25          # keep suggestions easy to edit
DRAIN_TOUCH_M = 3.0     # a puddle this close to an existing drain is already at the drain
MARGINS_M = (250.0, 600.0, 1e9)


class SuggestResult:
    def __init__(self):
        self.ditches = []
        self.lines = []          # plain words, one per puddle that got no ditch
        self.seconds = 0.0
        self.n_puddles = 0
        self.n_drained_already = 0
        self.n_at_drain = 0
        self.n_by_suggestion = 0
        self.n_no_outlet = 0
        self.n_not_tried = 0


class Coarse:
    """Coarse copy of the current surface for the route search (updated where a suggestion is cut in)."""

    def __init__(self, field, step=STEP_M):
        G = field.grid
        self.f = field
        self.k = k = max(1, int(round(step / G.res)))
        self.res = k * G.res
        self.ny, self.nx = -(-G.ny // k), -(-G.nx // k)
        self.x0, self.y0 = G.x0, G.y0
        self.z = np.full((self.ny, self.nx), np.nan)       # mean of the current surface
        self.zmin = np.full((self.ny, self.nx), np.nan)    # lowest spot (drain / ditch bottoms)
        self.ditch = np.zeros((self.ny, self.nx), bool)    # a ditch is cut here (>= 0.1 m)
        self.inside = hydro.block_reduce(field.inside.astype("f4"), k, "mean") >= 0.3
        self.update((0, G.ny, 0, G.nx))
        tr = __import__("rasterio").transform.from_origin(self.x0, self.y0, self.res, self.res)
        lines = [LineString(ln) for ln in field.vec.get("west", []) if len(ln) >= 2]
        if lines:
            dm = features.rasterize([(ln, 1) for ln in lines], out_shape=(self.ny, self.nx), transform=tr,
                                    all_touched=True).astype(bool)
            self.drain = nd.binary_dilation(dm, EIGHT)
        else:
            self.drain = np.zeros((self.ny, self.nx), bool)
        self.drain_lines = lines
        self.allowed = (nd.binary_dilation(self.inside, EIGHT, iterations=1) | self.drain) & np.isfinite(self.z)

    def update(self, box):
        f, k = self.f, self.k
        r0, r1, c0, c1 = box
        a0, a1 = max(r0 // k - 1, 0), min(-(-r1 // k) + 1, self.ny)
        b0, b1 = max(c0 // k - 1, 0), min(-(-c1 // k) + 1, self.nx)
        R0, R1 = a0 * k, min(a1 * k, f.grid.ny)
        C0, C1 = b0 * k, min(b1 * k, f.grid.nx)
        nz = f.newz[R0:R1, C0:C1]
        self.z[a0:a1, b0:b1] = hydro.block_reduce(nz, k, "mean")[:a1 - a0, :b1 - b0]
        self.zmin[a0:a1, b0:b1] = hydro.block_reduce(nz, k, "min")[:a1 - a0, :b1 - b0]
        with np.errstate(invalid="ignore"):
            cut = f.ground[R0:R1, C0:C1] - np.minimum(f.ground[R0:R1, C0:C1], f.union[R0:R1, C0:C1])
        self.ditch[a0:a1, b0:b1] = (hydro.block_reduce(np.nan_to_num(cut), k, "max") >= 0.1)[:a1 - a0, :b1 - b0]

    def xy(self, r, c):
        return self.x0 + (np.asarray(c) + 0.5) * self.res, self.y0 - (np.asarray(r) + 0.5) * self.res

    def rc(self, x, y):
        return (int(np.clip((self.y0 - y) // self.res, 0, self.ny - 1)),
                int(np.clip((x - self.x0) // self.res, 0, self.nx - 1)))


def _graph(cost, ok, res):
    """8-neighbour graph over the ok cells; edge weight = mean cell cost x step length."""
    H, W = cost.shape
    idx = np.full((H, W), -1, np.int64)
    n = int(ok.sum())
    idx[ok] = np.arange(n)
    cf = cost[ok]
    rows, cols, ws = [], [], []
    for dr, dc, L in ((0, 1, 1.0), (1, 0, 1.0), (1, 1, math.sqrt(2)), (1, -1, math.sqrt(2))):
        if dc >= 0:
            A, B = idx[0:H - dr, 0:W - dc], idx[dr:H, dc:W]
        else:
            A, B = idx[0:H - dr, -dc:W], idx[dr:H, 0:W + dc]
        m = (A >= 0) & (B >= 0)
        a, b = A[m], B[m]
        rows.append(a)
        cols.append(b)
        ws.append(0.5 * (cf[a] + cf[b]) * L * res + 1e-6)
    r = np.concatenate(rows)
    c = np.concatenate(cols)
    w = np.concatenate(ws)
    G = coo_matrix((np.r_[w, w], (np.r_[r, c], np.r_[c, r])), shape=(n, n)).tocsr()
    return G, idx


def _simplify(pts, tol):
    ln = LineString(pts)
    out = np.array(ln.simplify(tol).coords)
    while len(out) > MAX_VERTS:
        tol *= 1.5
        out = np.array(ln.simplify(tol).coords)
    return out


def suggest_ditches(field, min_in, min_sqft, max_n=25, step=STEP_M, progress=None, settings=None):
    """Add suggested ditches (kind 'suggested') to field.ditches and return a SuggestResult.
    Nothing of his is removed or changed."""
    t0 = time.time()
    res = SuggestResult()
    f = field
    G = f.grid
    st0 = (settings or f.defaults).copy()
    st0.bottom_ft = f.scraper_ft
    st0 = st0.validate()
    B = 2 * st0.half_bottom_m
    TAN = st0.tan
    GR = st0.grade
    dopt = st0.opt_depth_ft * D.FT2M
    dmax = st0.max_depth_ft * D.FT2M
    min_m = float(min_in) * 0.0254

    # 1. puddles that still hold water on the current surface (ditches cut in)
    dep, ins, kp = f.pond_now()
    pres = kp * G.res
    wet = filter_puddles(dep, ins, min_in, min_sqft, pres * pres)
    lab, n = nd.label(wet, structure=EIGHT)
    # displayed puddles that the ditches on the map already drain
    disp, nd_ = nd.label(f.pud_small, structure=EIGHT)
    if nd_:
        rr, cc = np.nonzero(disp)
        pt = f.pud_transform
        X = pt.c + (cc + 0.5) * pt.a
        Y = pt.f + (rr + 0.5) * pt.e
        r2 = np.clip(((G.y0 - Y) / pres).astype(int), 0, wet.shape[0] - 1)
        c2 = np.clip(((X - G.x0) / pres).astype(int), 0, wet.shape[1] - 1)
        still = np.bincount(disp[rr, cc], weights=wet[r2, c2], minlength=nd_ + 1)
        res.n_drained_already = int(np.sum(still[1:] == 0))
    res.n_puddles = n
    if n == 0:
        res.seconds = time.time() - t0
        return res
    znow = hydro.block_reduce(f.newz, kp, "min")
    level = znow + dep / hydro.M_TO_IN
    objs = nd.find_objects(lab)
    vol = nd.sum(np.nan_to_num(dep) * 0.0254 * pres * pres, lab, index=np.arange(1, n + 1))
    order = np.argsort(-vol)
    if len(order) > max_n:
        res.n_not_tried = len(order) - max_n
        order = order[:max_n]
    # lowest puddles first: a higher puddle can then simply join the ditch made for a lower one
    pitz_all = nd.minimum(np.nan_to_num(znow, nan=1e9), lab, index=np.arange(1, n + 1))
    order = sorted(order, key=lambda i: pitz_all[i])

    C = Coarse(f, step)
    drain_lines = C.drain_lines
    used_names = {d.name for d in f.ditches}

    def new_name():
        k = 1
        while f"S{k}" in used_names:
            k += 1
        used_names.add(f"S{k}")
        return f"S{k}"

    for count, i in enumerate(order):
        if progress:
            progress(count, len(order))
        lid = i + 1
        sl = objs[i]
        m = lab[sl] == lid
        rr, cc = np.nonzero(m)
        rr = rr + sl[0].start
        cc = cc + sl[1].start
        px = G.x0 + (cc + 0.5) * pres
        py = G.y0 - (rr + 0.5) * pres
        zc = znow[rr, cc]
        j = int(np.nanargmin(zc))
        pitx, pity, pitz = float(px[j]), float(py[j]), float(zc[j])
        lev = float(np.nanmax(level[rr, cc]))
        area_sqft = len(rr) * pres * pres * 10.7639
        tag = f"Puddle of {area_sqft:,.0f} sq ft (deepest {np.nanmax(dep[rr, cc]):.1f} in)"
        # already at an existing drain: no ditch needed
        if drain_lines:
            pts = [Point(x, y) for x, y in zip(px[::max(1, len(px) // 400)], py[::max(1, len(py) // 400)])]
            if any(min(ln.distance(p) for ln in drain_lines) <= DRAIN_TOUCH_M for p in pts):
                res.n_at_drain += 1
                res.lines.append(f"{tag}: already at {f.drain_short}. No ditch needed.")
                continue
        # drained by a suggestion made earlier in this run (its bottom runs through the puddle)
        u = D.sample_nearest(G, f.union, px, py)
        g = D.sample_nearest(G, f.ground, px, py)
        with np.errstate(invalid="ignore"):
            hit = (u < g - 0.03) & (u < lev - min_m)
        if hit.any():
            k = int(np.argmax(hit))
            who = f.ditch_at(float(px[k]), float(py[k]))
            res.n_by_suggestion += 1
            res.lines.append(f"{tag}: {who.name if who else 'a ditch'} already runs through it.")
            continue
        best = _best_route(f, C, (pitx, pity, pitz), lev, min_m, st0, B, TAN, GR, dopt, dmax)
        if best is None:
            res.n_no_outlet += 1
            res.lines.append(f"{tag}: no outlet found that keeps the min grade.")
            continue
        d, info = best
        d.name = new_name()
        d.suggest_info = dict(info, puddle_sqft=area_sqft, puddle_in=float(np.nanmax(dep[rr, cc])),
                              pit=(pitx, pity))
        f.ditches.append(d)
        f.refresh_union([d.bbox])
        C.update(d.bbox)
        res.ditches.append(d)
    if res.ditches:
        f.refresh_boxes([d.bbox for d in res.ditches])
    res.seconds = time.time() - t0
    return res


def _best_route(f, C, pit, lev, min_m, st0, B, TAN, GR, dopt, dmax):
    """Least-dirt suggestion for one puddle: (Ditch, info) or None."""
    from .field import Ditch
    pitx, pity, pitz = pit
    pr, pc = C.rc(pitx, pity)
    for margin in MARGINS_M:
        mc = int(margin / C.res)
        r0, r1 = max(pr - mc, 0), min(pr + mc + 1, C.ny)
        c0, c1 = max(pc - mc, 0), min(pc + mc + 1, C.nx)
        Z = C.z[r0:r1, c0:c1]
        ok = C.allowed[r0:r1, c0:c1].copy()
        ok[pr - r0, pc - c0] = True
        Ys, Xs = np.mgrid[r0:r1, c0:c1]
        dist = np.hypot(Ys - pr, Xs - pc) * C.res
        ref = pitz - dopt - GR * 1.1 * dist                   # bottom that starts under the puddle, min grade
        with np.errstate(invalid="ignore"):
            cut = np.maximum(np.nan_to_num(Z, nan=1e3) - ref, dopt)
        area = cut * (B + cut / TAN)                          # trapezoid cross-section (m2)
        deep = area * (1.0 + np.clip((cut - dmax) / 0.3, 0, None) ** 2)
        # outlets
        drain = C.drain[r0:r1, c0:c1] & (np.nan_to_num(C.zmin[r0:r1, c0:c1], nan=1e9) <= ref)
        ditch = C.ditch[r0:r1, c0:c1] & (np.nan_to_num(C.zmin[r0:r1, c0:c1], nan=1e9) <= ref) & ~C.drain[r0:r1, c0:c1]
        # field edge: an allowed cell next to the outside where the ground outside is lower (or off the map)
        outside = ~C.allowed[r0:r1, c0:c1]
        edge = ok & nd.binary_dilation(outside, EIGHT) & ~C.drain[r0:r1, c0:c1]
        if r0 == 0 or c0 == 0 or r1 == C.ny or c1 == C.nx:
            border = np.zeros_like(edge)
            if r0 == 0:
                border[0] = True
            if r1 == C.ny:
                border[-1] = True
            if c0 == 0:
                border[:, 0] = True
            if c1 == C.nx:
                border[:, -1] = True
            edge |= ok & border
        # ground just outside really lower; off the map is unknown, so a map-edge end must be shallow there
        zo = np.where(outside, np.nan_to_num(C.z[r0:r1, c0:c1], nan=np.inf), np.inf)
        lower_out = nd.minimum_filter(zo, size=5, mode="constant", cval=np.inf) <= ref - 0.02
        at_border = np.zeros_like(edge)
        at_border[0] |= r0 == 0
        at_border[-1] |= r1 == C.ny
        at_border[:, 0] |= c0 == 0
        at_border[:, -1] |= c1 == C.nx
        at_border |= nd.binary_dilation(~np.isfinite(C.z[r0:r1, c0:c1]), EIGHT)
        shallow = np.nan_to_num(Z, nan=1e3) - ref <= dopt + 0.05
        edge &= lower_out | (at_border & shallow)
        # an end right beside a drain / ditch should join it, not run along it to the edge
        near = nd.binary_dilation(C.drain[r0:r1, c0:c1] | C.ditch[r0:r1, c0:c1], EIGHT,
                                  iterations=max(1, int(round(10.0 / C.res))))
        edge &= ~near
        edge[pr - r0, pc - c0] = False
        outs = {"drain": drain & ok, "ditch": ditch & ok, "edge": edge}
        if not any(o.any() for o in outs.values()):
            continue
        cands = []
        for vname, cost in (("least", area), ("max-depth", deep)):
            Gr, idx = _graph(np.where(ok, cost, 0.0), ok, C.res)
            src = idx[pr - r0, pc - c0]
            Dist, pred = dijkstra(Gr, indices=src, return_predecessors=True)
            Dgrid = np.full(ok.shape, np.inf)
            Dgrid[ok] = Dist
            kinds = outs.items() if vname == "least" else [("any", outs["drain"] | outs["ditch"] | outs["edge"])]
            for kind, om in kinds:
                if not om.any():
                    continue
                dv = np.where(om, Dgrid, np.inf)
                e = np.unravel_index(int(np.argmin(dv)), dv.shape)
                if not np.isfinite(dv[e]):
                    continue
                node = idx[e]
                path = []
                while node >= 0 and node != src:
                    path.append(node)
                    node = pred[node]
                path.append(src)
                path = path[::-1]
                flat = np.flatnonzero(ok)
                cells = flat[np.array(path)]
                pr_, pc_ = np.divmod(cells, ok.shape[1])
                x, y = C.xy(pr_ + r0, pc_ + c0)
                pts = np.c_[x, y]
                pts[0] = (pitx, pity)
                okind = kind if kind != "any" else ("drain" if outs["drain"][e] else ("ditch" if outs["ditch"][e] else "edge"))
                cands.append((vname, okind, pts))
        # straight lines from the puddle to the outlet of the cheapest route of each kind
        for vname, okind, pts in list(cands):
            if vname == "least":
                cands.append(("straight", okind, np.array([pts[0], pts[-1]])))
        best = None
        tried = []
        for vname, okind, pts in cands:
            verts = _simplify(pts, 0.75 * C.res) if len(pts) > 2 else pts
            verts, outlet = _finish_end(f, verts, okind)
            if verts is None or len(verts) < 2 or D.polyline_s(verts)[-1] < 3.0:
                continue
            d = Ditch("S", verts, st0.copy(), "suggested")
            d.outlet = outlet
            f.compute(d)
            # rank by the dirt this ditch adds to what is already cut (shared dirt is not counted twice)
            r0_, r1_, c0_, c1_ = d.bbox
            v = D.m3_to_yd3(D.volume_m3(np.nan_to_num(f.newz[r0_:r1_, c0_:c1_], nan=-1e9), d.surf, f.cell_area))
            d.extra_yd3 = v
            good = d.inv[0] <= min(lev - min_m, pitz + 0.05) + 1e-6
            if good and outlet is None:
                good = _daylight_ok(f, d)
            tried.append((vname, okind, round(v, 1), bool(good)))
            if good and (best is None or v < best[0].extra_yd3 - 1e-9):
                best = (d, vname, okind)
        if best is not None:
            d, vname, okind = best
            alts = [t[2] for t in tried if t[3] and t[2] > d.extra_yd3 + 1e-6]
            return d, dict(route=vname, outlet_kind=okind, tried=tried, extra_yd3=d.extra_yd3,
                           next_best_yd3=min(alts) if alts else None)
    return None


def _finish_end(f, verts, kind):
    """Put the last point on the receiving ditch centreline / the drain line. Returns (verts, outlet)."""
    from .field import WEST
    verts = np.array(verts, "f8")
    x, y = verts[-1]
    if kind == "drain":
        best = None
        for ln in f.vec.get("west", []):
            L = LineString(ln)
            q = L.interpolate(L.project(Point(x, y)))
            dd = q.distance(Point(x, y))
            if best is None or dd < best[0]:
                best = (dd, q.x, q.y)
        if best is None:
            return None, None
        verts[-1] = (best[1], best[2])
        return verts, WEST
    if kind == "ditch":
        best = None
        for d in f.ditches:
            if not hasattr(d, "x"):
                continue
            dist = np.hypot(d.x - x, d.y - y)
            k = int(np.argmin(dist))
            lim = d.nums.get("top_width_max_ft", 0) * D.FT2M / 2 + 3.0
            if dist[k] <= lim and (best is None or dist[k] < best[0]):
                best = (float(dist[k]), float(d.x[k]), float(d.y[k]), d.name)
        if best is None:
            return None, None
        verts[-1] = (best[1], best[2])
        return verts, best[3]
    return verts, None


def _daylight_ok(f, d):
    """Field-edge outlet: the ground just past the end (outside the field) is not higher than the bottom.
    Off the map is unknown: then the end itself must be shallow (the ditch comes up to the surface)."""
    x, y = d.x[-1], d.y[-1]
    G = f.grid
    a = np.linspace(0, 2 * math.pi, 24, endpoint=False)
    lowest = np.inf
    off_any = False
    for r in (3.0, 6.0, 9.0):
        X, Y = x + r * np.cos(a), y + r * np.sin(a)
        off = (X < G.x0) | (X > G.x0 + G.nx * G.res) | (Y > G.y0) | (Y < G.y0 - G.ny * G.res)
        ins = D.sample_nearest(G, f.inside, X, Y).astype(bool)
        z = D.sample(G, f.newz, X, Y)
        off = off | ~np.isfinite(z)
        off_any |= bool(off.any())
        m = ~ins & ~off
        if m.any():
            lowest = min(lowest, float(np.min(z[m])))
    if lowest <= d.inv[-1] + 0.05:
        return True
    end_cut = float(d.zg[-1] - d.inv[-1]) if np.isfinite(d.zg[-1]) else 1e9
    return off_any and end_cut <= d.settings.opt_depth_ft * D.FT2M + 0.05
