"""Closed-basin pond depth ("rain until every dip that cannot drain off the map edge is full").

Same idea as the Field 1 puddle raster: fill every dip up to its spill level; pond depth = filled - ground.
Not a set rain amount, no topsoil. Heights are used exactly as given (no shift).

Method: the fill level of a cell is the lowest possible "highest point" on any path from that cell off
the map (minimax path). On a minimum spanning tree of the 8-neighbour grid (edge weight = the higher of the
two cells, plus one 'off the map' node joined to every edge cell) that minimax path is the tree path, so
the fill level is the largest edge weight on the way to the root. scipy builds the tree in C and the path
maximum is done by pointer jumping, so a 1.7 million cell field fills in about a second.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import ndimage as nd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order, minimum_spanning_tree

M_TO_IN = 1.0 / 0.0254


def fill_depressions(z):
    """Filled surface (same shape). NaN cells are 'off the map' (water drains into them)."""
    z = np.asarray(z, "f8")
    H, W = z.shape
    fin = np.isfinite(z)
    n = int(fin.sum())
    out = np.full(z.shape, np.nan)
    if n == 0:
        return out
    idx = np.full(z.shape, -1, np.int32)
    idx[fin] = np.arange(n, dtype=np.int32)
    zf = z[fin]
    zmin = float(zf.min())
    rows, cols, ws = [], [], []
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        if dc >= 0:
            A = idx[0:H - dr, 0:W - dc]
            B = idx[dr:H, dc:W]
        else:
            A = idx[0:H - dr, -dc:W]
            B = idx[dr:H, 0:W + dc]
        ok = (A >= 0) & (B >= 0)
        a, b = A[ok], B[ok]
        rows.append(a)
        cols.append(b)
        ws.append(np.maximum(zf[a], zf[b]) - zmin + 1.0)       # +1: csgraph drops zero weights
    pad = np.pad(fin, 1, constant_values=False)
    edge = fin & ~nd.binary_erosion(pad, np.ones((3, 3), bool))[1:-1, 1:-1]
    e = idx[edge]
    rows.append(e)
    cols.append(np.full(len(e), n, np.int32))
    ws.append(zf[e] - zmin + 1.0)
    G = coo_matrix((np.concatenate(ws), (np.concatenate(rows), np.concatenate(cols))), shape=(n + 1, n + 1)).tocsr()
    del rows, cols, ws
    T = minimum_spanning_tree(G)
    del G
    T = T + T.T
    _, pred = breadth_first_order(T, n, directed=False, return_predecessors=True)
    w1 = np.r_[zf - zmin + 1.0, 0.0]
    par = pred.astype(np.int64)
    par[n] = n
    par[par < 0] = n                           # (unreachable cells: none, every cell has a path off the map)
    val = np.maximum(w1, w1[par])              # weight of the edge to the parent (root edge = own height)
    val[n] = 0.0
    p = par
    while True:
        nv = np.maximum(val, val[p])
        pp = p[p]
        val = nv
        if np.array_equal(pp, p):
            break
        p = pp
    out[fin] = val[:n] + zmin - 1.0
    return out


def pond_depth_in(z):
    """Closed-basin pond depth in INCHES (0 where water can run off), NaN where z is NaN."""
    z = np.asarray(z, "f8")
    f = fill_depressions(z)
    d = (f - z) * M_TO_IN
    d[np.isfinite(d) & (d < 0)] = 0.0
    return d.astype("f4")


# ------------------------------------------------------------------ existing drains (sitting water only)
CHANNEL_R_M = 6.0      # channel bottom = lowest ground within this radius of the drawn drain line
CHANNEL_STEP_M = 1.0
MAX_SILL_M = 0.3048    # a bump up to 1 ft over the channel upstream of it is a sill; a higher climb is a real dam


def channel_bottom(ds, coords, z_scale=1.0, radius=CHANNEL_R_M, step=CHANNEL_STEP_M):
    """Channel bottom along one drawn drain line, read from the elevation file `ds` at its own resolution.

    Returns dict(s, z, x, y, lx, ly): station (m along the line), lowest ground within `radius` of that
    station, where that lowest ground is, and the station point on the line. Row/col from the affine: c = (x - T.c) / px, r = (T.f - y) / py.
    Read in short windows so a long drain never loads a big block of the file."""
    from rasterio.windows import Window
    from shapely.geometry import LineString
    L = LineString(np.asarray(coords, "f8")[:, :2])
    if L.length <= 0:
        return None
    import shapely
    s = np.r_[np.arange(0.0, L.length, step), L.length]
    pts = shapely.get_coordinates(shapely.line_interpolate_point(L, s))[:, :2]
    T = ds.transform
    px, py = abs(T.a), abs(T.e)
    kc, kr = int(math.ceil(radius / px)), int(math.ceil(radius / py))
    yy, xx = np.mgrid[-kr:kr + 1, -kc:kc + 1]
    disk = (xx * px) ** 2 + (yy * py) ** 2 <= radius * radius
    dr, dc = yy[disk], xx[disk]                 # disk cells as offsets from the station cell
    z = np.full(len(s), np.nan)
    bx, by = pts[:, 0].copy(), pts[:, 1].copy()
    cc = np.rint((pts[:, 0] - T.c) / px).astype(int)
    rr = np.rint((T.f - pts[:, 1]) / py).astype(int)
    nod = ds.nodata
    for a in range(0, len(s), 80):
        b = min(a + 80, len(s))
        c0, c1 = cc[a:b].min() - kc, cc[a:b].max() + kc + 1
        r0, r1 = rr[a:b].min() - kr, rr[a:b].max() + kr + 1
        w = np.full((r1 - r0, c1 - c0), np.nan)
        a0, a1 = max(r0, 0), min(r1, ds.height)
        b0, b1 = max(c0, 0), min(c1, ds.width)
        if a1 > a0 and b1 > b0:
            part = ds.read(1, window=Window(b0, a0, b1 - b0, a1 - a0), masked=True)
            w[a0 - r0:a1 - r0, b0 - c0:b1 - c0] = part.filled(np.nan)
        if nod is not None:
            w[w == nod] = np.nan
        w[w < -1000] = np.nan
        w *= z_scale
        w[np.isnan(w)] = np.inf
        R = (rr[a:b] - r0)[:, None] + dr[None, :]
        C = (cc[a:b] - c0)[:, None] + dc[None, :]
        v = w[R, C]
        j = np.argmin(v, axis=1)
        k = np.arange(b - a)
        zz = v[k, j]
        good = np.isfinite(zz)
        z[a:b] = np.where(good, zz, np.nan)
        bx[a:b] = np.where(good, T.c + (cc[a:b] + dc[j] + 0.5) * px, bx[a:b])
        by[a:b] = np.where(good, T.f - (rr[a:b] + dr[j] + 0.5) * py, by[a:b])
    ok = np.isfinite(z)
    if ok.sum() < 2:
        return None
    return dict(s=s[ok], z=z[ok], x=bx[ok], y=by[ok], lx=pts[ok, 0], ly=pts[ok, 1])


def downhill(z, max_sill=MAX_SILL_M):
    """Channel bottom profile -> (order, surface water can run down).

    `order` turns the profile high end first. The surface is the running minimum from the HIGH end toward
    the low end (np.minimum.accumulate), so it only knocks down local sills: it never goes below a measured
    low, never lowers the upstream channel to the outlet height and is not a new design grade.
    A stretch that truly climbs, more than `max_sill` above the channel upstream of it, is a real dam: it
    is kept as measured and the running minimum starts again at its crest, so water behind it still sits.
    Where the channel climbs to its end and cannot run out, the lowered cells dead-end against real
    ground, so water in that sag still sits too."""
    z = np.asarray(z, "f8")
    order = np.arange(len(z)) if z[0] >= z[-1] else np.arange(len(z))[::-1]
    p = z[order]
    run = np.minimum.accumulate(p)
    start = 0
    while True:
        over = np.nonzero(p[start:] - run[start:] > max_sill)[0]
        if not len(over):
            return order, run
        i = start + int(over[0])
        a = i                                   # foot of the climb: first point of this raised stretch
        while a > start and p[a - 1] > run[a - 1]:
            a -= 1
        j = i                                   # end of the raised stretch (back down to the running min)
        while j < len(p) and p[j] > run[j]:
            j += 1
        m = a + int(np.argmax(p[a:j]))          # crest of the dam
        run[a:m + 1] = p[a:m + 1]
        run[m:] = np.minimum.accumulate(p[m:])
        start = m + 1


def breach_channels(z, transform, channels):
    """A COPY of grid `z` with each existing drain's channel set to its downhill surface (sills knocked
    down, nothing raised). `channels` = [dict(lx, ly, run)]: the drain line station points (1 m apart) and
    the downhill surface there. Each station's cell and its 8 neighbours (so the ~1 m grid connects, not a
    wide buffer) become min(cell, surface). Used only for the sitting-water fill; real ground is unchanged."""
    out = np.array(z, "f8", copy=True)
    T = transform
    H, W = out.shape
    for ch in channels:
        c = np.floor((np.asarray(ch["lx"]) - T.c) / T.a).astype(int)
        r = np.floor((np.asarray(ch["ly"]) - T.f) / T.e).astype(int)
        v = np.asarray(ch["run"], "f8")
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                rr, cc = r + dr, c + dc
                ok = (rr >= 0) & (rr < H) & (cc >= 0) & (cc < W)
                rr, cc, val = rr[ok], cc[ok], v[ok]
                fin = np.isfinite(out[rr, cc])
                np.minimum.at(out, (rr[fin], cc[fin]), val[fin])
    return out


def sitting_water_in(z, transform, channels=()):
    """Water still sitting after rain (inches): closed-basin fill from the map edge on a copy of the
    ground where existing drains can run, minus the REAL ground. Water that can run, runs."""
    z = np.asarray(z, "f8")
    zz = breach_channels(z, transform, channels) if channels else z
    f = fill_depressions(zz)
    d = (f - z) * M_TO_IN
    d[np.isfinite(d) & (d < 0)] = 0.0
    return d.astype("f4")


def block_mean_file(path, k, shape, z_scale=1.0, workers=8):
    """Exact k x k block mean of band 1 of a north-up GeoTIFF from its top-left corner, `shape` output
    cells (whole blocks only). Read in windows that line up with the file's own tiles and are a multiple
    of k, so every compressed tile is decoded once, a few threads at a time (each with its own handle),
    with a small GDAL cache. Sums are float64 so the result is the plain mean."""
    import math as _m
    import threading
    from concurrent.futures import ThreadPoolExecutor

    import rasterio
    from rasterio.windows import Window
    H, W = shape
    out = np.full((H, W), np.nan)
    with rasterio.open(path) as ds0:
        bh, bw = ds0.block_shapes[0]
        nod = ds0.nodata
    hh = _m.lcm(k, bh) if _m.lcm(k, bh) <= 4096 else k * max(1, 1024 // k)
    ww = _m.lcm(k, bw) if _m.lcm(k, bw) <= 4096 else k * max(1, 1024 // k)
    local = threading.local()
    opened = []

    def tile(rc):
        r0, c0 = rc
        ds = getattr(local, "ds", None)
        if ds is None:
            ds = local.ds = rasterio.open(path)
            opened.append(ds)
        r1, c1 = min(r0 + hh, H * k), min(c0 + ww, W * k)
        blk = ds.read(1, window=Window(c0, r0, c1 - c0, r1 - r0))
        bad = ~np.isfinite(blk) | (blk < -1000)
        if nod is not None:
            bad |= blk == nod
        blk[bad] = 0.0
        h2, w2 = (r1 - r0) // k, (c1 - c0) // k
        tot = blk.reshape(h2, k, w2, k).sum(axis=(1, 3), dtype="f8")
        cnt = (~bad).reshape(h2, k, w2, k).sum(axis=(1, 3))
        with np.errstate(invalid="ignore", divide="ignore"):
            out[r0 // k:r0 // k + h2, c0 // k:c0 // k + w2] = np.where(cnt > 0, tot / cnt, np.nan)

    jobs = [(r, c) for r in range(0, H * k, hh) for c in range(0, W * k, ww)]
    try:
        with rasterio.Env(GDAL_CACHEMAX=64):
            with ThreadPoolExecutor(workers) as ex:
                list(ex.map(tile, jobs))
    finally:
        for ds in opened:
            ds.close()
    return out * z_scale if z_scale != 1.0 else out


def block_reduce(a, k, how="mean"):
    """NaN-aware k x k block mean / min (edge blocks partly filled)."""
    a = np.asarray(a, "f8")
    H, W = a.shape
    h, w = -(-H // k), -(-W // k)
    p = np.full((h * k, w * k), np.nan)
    p[:H, :W] = a
    b = p.reshape(h, k, w, k)
    with np.errstate(invalid="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            if how == "min":
                return np.nanmin(b, axis=(1, 3))
            if how == "max":
                return np.nanmax(b, axis=(1, 3))
            return np.nanmean(b, axis=(1, 3))
