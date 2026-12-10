# -*- coding: utf-8 -*-
"""RUNG 9: surface-statistic + SOL-extension regression gates.

Locks the two v6_smooth bugfixes so the exact failures that motivated them
cannot come back silently:

  * the pixel-binned ``_surface_stats`` overshoot the LCFS area by 49.86%
    (3.906841 m2 vs 2.606975 m2) and injected 66.999 mm RMS noise into <R>,
    which then fed J_phi inversion.  Gate: sum of shell areas must close to
    the shoelace LCFS area within 0.3%.

  * ``np.interp`` held density and temperature FLAT for all psi_N >= 1,
    pinning T at 30.000 eV where the reference case has 5.17 eV -- a 13.98x
    resistivity error under ``eta_T_dependent = .t.``.  Gate: both SOL tails
    must be strictly decreasing and C1 at psi_N = 1.

Run with ``EQDSK_REF`` pointing at a readable g-file (any EQDSK you may use):

    $env:EQDSK_REF = "<path to your g-file>"
    python tests\\rung9_surface_sol.py
"""
from __future__ import print_function

import os
import sys

import numpy as np
from scipy.interpolate import CubicSpline

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from eqdsk_gs_rebuild import contour as CT   # noqa: E402
from eqdsk_gs_rebuild import gfile_io as io  # noqa: E402
from eqdsk_gs_rebuild import rebuild as RB   # noqa: E402

FAIL = []


def check(name, ok, detail=""):
    if ok:
        print("  [PASS] %-52s %s" % (name, detail))
    else:
        print("  [FAIL] %-52s %s" % (name, detail))
        FAIL.append(name)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    ref = argv[0] if argv else os.environ.get("EQDSK_REF", "")
    if not ref or not os.path.exists(ref):
        print("SKIP: no readable g-file (pass it as argv[1] or set EQDSK_REF)")
        return 77

    g = io.read_eqdsk(ref)
    R = np.asarray(g["R"], float)
    Z = np.asarray(g["Z"], float)
    psi = np.asarray(g["psirz"], float)
    psi_ax, psi_bnd = float(g["ssimag"]), float(g["ssibry"])
    n_psi = 193
    print("g-file %s (nr=%d nz=%d)" % (ref, g["nr"], g["nz"]))

    # ------------------------------------------------------------ gate 1
    print("\n[1] shell-area closure (the 49.86%% binning overshoot)")
    lc = CT.contour_path(R, Z, psi, psi_bnd)
    if lc is None:
        check("LCFS contour found", False)
        return 1
    A_lcfs = 0.5 * abs(np.dot(lc[:-1, 0], lc[1:, 1]) - np.dot(lc[1:, 0], lc[:-1, 1]))
    Ravg, Rin, a = RB._surface_stats(
        R, Z, psi, psi_ax, psi_bnd, n_psi,
        ax_r=float(g["rmaxis"]),
        ax_z=float(g["zmaxis"]) if g.get("zmaxis") is not None else None)
    ratio = float(a.sum()) / A_lcfs
    check("sum(a) / A_LCFS in [0.997, 1.003]", 0.997 <= ratio <= 1.003,
          "%.9f  (sum %.9f / lcfs %.9f m2)" % (ratio, a.sum(), A_lcfs))

    # ------------------------------------------------------------ gate 2
    print("\n[2] <R> must descend monotonically from the axis outward")
    dR = np.diff(Ravg)
    n_up = int((dR > 1e-9).sum())
    check("no upward step in <R>", n_up == 0,
          "%d upward steps out of %d" % (n_up, dR.size))
    print("       <R>[0]=%.6f  <R>[-1]=%.6f" % (Ravg[0], Ravg[-1]))

    # ------------------------------------------------------------ gate 3
    print("\n[3] SOL extension: strictly decreasing + C1 at psi_N = 1")
    psi_core = np.linspace(0.0, 1.0, int(g["nr"]))
    psi_sol = 1.0 + 0.4 * (np.arange(1, 65, dtype=float) / 64.0)
    # synthetic cores spanning the two branches of extend_sol_c1
    cases = {
        "steep core (natural branch)": np.exp(-4.0 * psi_core),
        "flat core (damped branch)": 1.0 - 0.3 * psi_core ** 0.5,
    }
    for tag, core in cases.items():
        floor = 0.01 * float(core[0])
        if float(core[-1]) <= floor:
            continue
        sol = RB.extend_sol_c1(psi_core, core, psi_sol, floor, None)
        dec = bool(np.all(np.diff(sol) < 0.0))
        g0 = float(CubicSpline(psi_core, core).derivative()(1.0))
        h = 1e-6
        gr = (float(RB.extend_sol_c1(psi_core, core, np.array([1.0 + h]),
                                     floor, None)[0]) - float(core[-1])) / h
        c1 = abs(gr - g0) <= 1e-3 * max(abs(g0), 1e-12)
        check("%s: strictly decreasing" % tag[:30], dec)
        check("%s: C1 at psi=1" % tag[:30], c1,
              "gL=%.6e gR=%.6e ratio=%.6f"
              % (g0, gr, gr / g0 if g0 else float("nan")))

    # ------------------------------------------------------------ gate 4
    print("\n[4] W (dA/dpsi_N) must grow outward, no topology flip")
    # a = W*weight, so invert the trapezoid weights to recover W.
    # W is NOT point-wise monotone: it starts from the analytic axis value
    # W(0)=2*pi/sqrt(det Hess) and the first few shells can wobble by ~3%
    # while the contour is still under-resolved (16 vertices at k=1).  What
    # must hold is that W grows overall and never flips arbitrarily.
    wts = np.full(n_psi, 1.0 / (n_psi - 1))
    wts[0] = wts[-1] = 0.5 / (n_psi - 1)
    W = a / wts
    check("W finite and positive", bool(np.all(np.isfinite(W)) and np.all(W > 0)))
    check("W grows at least 4x from axis to the last shell",
          float(W[-1] / W[0]) >= 4.0, "W[-1]/W[0] = %.3f" % (W[-1] / W[0]))
    jumps = np.diff(W) / W[:-1]
    # near the separatrix |grad psi| -> 0 at the X point, so W legitimately
    # climbs fast there; the planned guard is that it stays finite and the
    # core (k <= 0.9*n) is well behaved.
    core_j = jumps[: int(0.9 * n_psi)]
    check("core W jumps bounded (<25%)", float(np.abs(core_j).max()) <= 0.25,
          "max |rel| jump over k<0.9n = %.4f%%" % (100 * np.abs(core_j).max()))

    print("\n" + "=" * 70)
    if FAIL:
        print("RUNG 9 FAILED: %d check(s): %s" % (len(FAIL), ", ".join(FAIL)))
        return 1
    print("RUNG 9 PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
