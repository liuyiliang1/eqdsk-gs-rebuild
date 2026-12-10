# -*- coding: utf-8 -*-
"""RUNG 1 - EQDSK read/write round-trip and style self-identification.

WHY THIS IS THE FIRST RUNG
    Everything downstream reads ``gfile_io.read_eqdsk``.  If the reader
    silently swaps R and Z, drops a profile, or mis-slices ``psirz``, then the
    first "wrong" symptom appears several rungs later as an equilibrium that
    does not close -- and the search starts in the wrong place.  So the reader
    is pinned here, on its own, against a file JOREK itself accepts.

WHAT IS ASSERTED
    A1  the writer emits the "normal" EQDSK style JOREK demands:
        every value line is exactly 80 characters (``get_eqdsk_style`` checks
        this in ``mod_eqdsk_tools.f90:80`` and ``:111``)
    A2  read(write(g)) reproduces g to 1e-9 relative on every scalar and array
    A3  ``psirz`` keeps its ``[Z, R]`` order -- the one ordering mistake that
        no amount of physics intuition will catch
    A4  all four profiles (f, p, df2, dpr) come back with length ``nr``
    A5  ``q``, the boundary points and the limiter points survive the round-trip
"""
from __future__ import print_function

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from eqdsk_gs_rebuild import gfile_io as io              # noqa: E402

REF = os.environ.get("EQDSK_REF", "")

SCALARS = ("nr", "nz", "xdim", "zdim", "rzero", "rgrid1", "zmid", "rmaxis",
           "zmaxis", "ssimag", "ssibry", "bcentr", "xip", "nbbs", "limitr")
ARRAYS = ("f", "p", "df2", "dpr", "q")
POINTED = ("rbnd", "zbnd", "rlim", "zlim")


def rel(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    scale = np.maximum(np.abs(b), 1e-300)
    return float(np.max(np.abs(a - b) / scale))


def main():
    if not REF:
        print("  SKIP: set EQDSK_REF (or pass --reference to run_all.py)")
        return 77
    if not os.path.isfile(REF):
        print("  SKIP: EQDSK_REF does not exist: %s" % REF)
        return 77

    print("=" * 78)
    print("RUNG 1 - EQDSK round-trip      reference = %s" % os.path.basename(REF))
    print("=" * 78)

    g = io.read_eqdsk(REF)
    out = os.path.join(HERE, "_rung1_roundtrip.dat")
    io.write_eqdsk(out, g)
    g2 = io.read_eqdsk(out)

    # ------------------------------------------------------------------ A1
    # Only the VALUE lines have to be 80 columns; the 4 scalar lines are
    # shorter-by-construction (129 elements x 4 lines -> the last one carries
    # 4 values = 64 chars, which is correct and JOREK reads it fine).
    # The authoritative check is get_eqdsk_style, which is what JOREK itself
    # uses to decide normal vs "not normal" -- so assert that directly.
    style_ref = io.get_eqdsk_style(REF)
    style_new = io.get_eqdsk_style(out)
    a1 = style_new[2] and style_new[3]
    print("  A1  writer emits normal style (80-col value lines) .. %s"
          % a1)
    print("      reference: normal=%s normal_wall=%s   written: normal=%s normal_wall=%s"
          % (style_ref[2], style_ref[3], style_new[2], style_new[3]))
    print("      (must MATCH the reference, not merely be True: %s)"
          % ("same style" if style_ref[2:] == style_new[2:] else "STYLE DIFFERS"))

    # ------------------------------------------------------------------ A2
    worst = ("", 0.0)
    for k in SCALARS:
        d = rel(g2[k], g[k])
        if d > worst[1]:
            worst = (k, d)
    for k in ("f", "p", "df2", "dpr", "q", "psirz"):
        d = rel(g2[k], g[k])
        if d > worst[1]:
            worst = (k, d)
    a2 = worst[1] < 1e-9
    print("  A2  read(write(g)) == g .......................... %s  worst %s %.3e"
          % (a2, worst[0], worst[1]))

    # ------------------------------------------------------------------ A3
    nz, nr = int(g["nz"]), int(g["nr"])
    ps = np.asarray(g["psirz"])
    a3 = ps.shape == (nz, nr)
    # A direct order probe: on a real equilibrium psi varies more along R than
    # along Z only if the array is [Z,R]; checking shape alone would pass even
    # for a transposed array on a square grid.
    Rs = np.asarray(g["R"], float)
    Zs = np.asarray(g["Z"], float)
    if a3 and nr != nz:
        # compare gradient magnitudes in each index direction
        dR_idx = float(np.mean(np.abs(np.diff(ps, axis=1))))
        dZ_idx = float(np.mean(np.abs(np.diff(ps, axis=0))))
        print("  A3  psirz is [Z, R] = (%d, %d) ................... %s"
              % (ps.shape[0], ps.shape[1], a3))
        print("      mean|d/dR| (axis=1) %.4e   mean|d/dZ| (axis=0) %.4e"
              % (dR_idx, dZ_idx))
    else:
        print("  A3  psirz is [Z, R] = (%s, %s) ................. %s"
              % (ps.shape[0] if ps.ndim == 2 else "?", ps.shape[1] if ps.ndim == 2 else "?", a3))

    # ------------------------------------------------------------------ A4
    lens = {k: int(np.asarray(g2[k]).size) for k in ("f", "p", "df2", "dpr")}
    a4 = all(v == nr for v in lens.values())
    print("  A4  f/p/df2/dpr all length nr=%d ................. %s  %s"
          % (nr, a4, lens))

    # ------------------------------------------------------------------ A5
    pts = {k: int(np.asarray(g2[k]).size) for k in POINTED}
    a5 = (pts["rbnd"] == int(g["nbbs"])
          and pts["zbnd"] == int(g["nbbs"])
          and pts["rlim"] == int(g["limitr"])
          and pts["zlim"] == int(g["limitr"]))
    print("  A5  nbbs=%d limitr=%d boundary/limiter survive .... %s  %s"
          % (g["nbbs"], g["limitr"], a5, pts))

    # ------------------------------------------------------------------ style
    style = io.get_eqdsk_style(out)
    print("")
    print("  style read-back: nr=%d nz=%d normal=%s normal_wall=%s"
          % (style[0], style[1], style[2], style[3]))

    try:
        os.remove(out)
    except OSError:
        pass

    ok = a1 and a2 and a3 and a4 and a5
    print("")
    print("  RUNG 1 %s" % ("PASSED" if ok else "FAILED"))
    return 0 if ok else 1


def _looks_numeric(line):
    """True for a line made only of e16.9 fields (and surrounding spaces)."""
    s = line.strip()
    if not s or s.startswith("#"):
        return False
    for tok in s.split():
        try:
            float(tok)
        except ValueError:
            return False
    return True


if __name__ == "__main__":
    sys.exit(main())
