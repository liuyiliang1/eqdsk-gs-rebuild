# -*- coding: utf-8 -*-
"""Parity test: numpy contour_path vs the matplotlib version it replaced.

WHY THIS EXISTS
    ``contour_path`` defines the DOMAIN BOUNDARY -- the psi=ssibry contour of
    the reference g-file.  If the numpy replacement picks a different ring
    (or a truncated one) the whole equilibrium is solved on the wrong region
    and every downstream number is quietly wrong.  So the replacement is
    accepted only if, on the real reference g-file, it reproduces the
    matplotlib contour to within a fraction of one grid cell.

ASSERTIONS
    A1  both return a closed ring with > 8 vertices
    A2  enclosed area agrees to < 1%
    A3  the same set of grid cells is inside (mismatch < 0.5% of cells)
    A4  bounding box agrees to < 1 cell
"""
from __future__ import print_function

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from eqdsk_gs_rebuild import gfile_io as io          # noqa: E402
from eqdsk_gs_rebuild import contour as CT           # noqa: E402

GS = CT   # the callable moved to contour.py; keep the old spelling in the body

REF = os.environ.get("EQDSK_REF", "")


def mpl_contour(R, Z, field, level):
    """The ORIGINAL matplotlib implementation, kept here only as an oracle."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    cs = ax.contour(R, Z, field, levels=[level])
    segs = cs.allsegs[0]
    plt.close(fig)
    if not segs:
        return None
    p = np.asarray(max(segs, key=len))
    if len(p) < 8:
        return None
    return p


def poly_area(p):
    x, y = p[:, 0], p[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def inside(poly, r, z):
    """Ray-casting point-in-polygon, vectorised."""
    pr = np.asarray(r).ravel()
    pz = np.asarray(z).ravel()
    out = np.zeros(pr.size, dtype=bool)
    n = poly.shape[0]
    for i in range(n):
        y1 = poly[i, 1]
        y2 = poly[(i + 1) % n, 1]
        if y1 == y2:
            continue
        cond = (y1 > pz) != (y2 > pz)
        if not cond.any():
            continue
        x1 = poly[i, 0]
        x2 = poly[(i + 1) % n, 0]
        xint = (x2 - x1) * (pz - y1) / (y2 - y1) + x1
        out ^= cond & (pr < xint)
    return out


def main():
    if not REF or not os.path.isfile(REF):
        print("SKIP: set EQDSK_REF to a g-file path")
        return 77
    g = io.read_eqdsk(REF)
    R, Z = g["R"], g["Z"]
    ax, bd = float(g["ssimag"]), float(g["ssibry"])
    gref = (g["psirz"] - ax) / (bd - ax)

    p_new = GS.contour_path(R, Z, gref, 1.0)
    p_old = mpl_contour(R, Z, gref, 1.0)
    ok = True

    if p_new is None or p_old is None:
        print("A1 closed ring            FAIL (new=%s old=%s)"
              % (p_new is None, p_old is None))
        return 1
    print("A1 closed ring            PASS  (%d vs %d vertices)"
          % (len(p_new), len(p_old)))

    a_new, a_old = poly_area(p_new), poly_area(p_old)
    rel = abs(a_new - a_old) / a_old
    ok &= rel < 0.01
    print("A2 enclosed area          %s  new %.6e / old %.6e (rel %.3e)"
          % ("PASS" if rel < 0.01 else "FAIL", a_new, a_old, rel))

    RR, ZZ = np.meshgrid(R, Z)
    m_new = inside(p_new, RR, ZZ)
    m_old = inside(p_old, RR, ZZ)
    nmis = int((m_new != m_old).sum())
    frac = nmis / float(m_new.size)
    ok &= frac < 0.005
    print("A3 same inside cells      %s  %d / %d cells differ (%.3f%%)"
          % ("PASS" if frac < 0.005 else "FAIL", nmis, m_new.size, frac * 100.0))

    dR = abs(R[1] - R[0])
    dZ = abs(Z[1] - Z[0])
    dbb = max(abs(p_new[:, 0].min() - p_old[:, 0].min()),
              abs(p_new[:, 0].max() - p_old[:, 0].max()),
              abs(p_new[:, 1].min() - p_old[:, 1].min()),
              abs(p_new[:, 1].max() - p_old[:, 1].max()))
    ok &= dbb < max(dR, dZ)
    print("A4 bounding box           %s  max edge difference %.4e m (cell %.4e)"
          % ("PASS" if dbb < max(dR, dZ) else "FAIL", dbb, max(dR, dZ)))

    print()
    print("RESULT:", "ALL PASS" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
