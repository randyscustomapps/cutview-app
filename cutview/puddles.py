"""Live puddles from the closed-basin pond-depth raster (inches). One blue. Inside the field only.

Keep cells deeper than Min depth, group touching cells (8-neighbour) into puddles, drop puddles smaller
than Min puddle size. No rain-amount slider, no topsoil. The west drain is not special-cased.
"""
import numpy as np
from scipy import ndimage as nd

SQFT_PER_M2 = 10.7639104
EIGHT = np.ones((3, 3), bool)


def filter_puddles(depth_in, inside, min_depth_in=2.0, min_area_sqft=2500.0, cell_area_m2=1.0):
    """Boolean mask of the puddles to draw."""
    d = np.asarray(depth_in, dtype="f8")
    wet = np.isfinite(d) & (d > min_depth_in) & np.asarray(inside, bool)
    if min_area_sqft <= 0 or not wet.any():
        return wet
    lab, n = nd.label(wet, structure=EIGHT)
    if n == 0:
        return wet
    counts = np.bincount(lab.ravel())
    area = counts * cell_area_m2 * SQFT_PER_M2
    keep = area >= min_area_sqft
    keep[0] = False
    return keep[lab]
