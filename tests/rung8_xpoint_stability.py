# -*- coding: utf-8 -*-
"""RUNG 8 - end-to-end rebuild consistency and post-JOREK X-point stability.

WHY THIS RUNG EXISTS
    Rungs 1-6 test individual modules, not the end-to-end ``rebuild.py`` CLI.
    Two production regressions slipped past rungs 1-6:
      1. ``jorek_ffprime`` forgot to divide by ``dpsi`` (off by 0.53x vs df2).
      2. Affine exterior rescaling left a surface current sheet on the LCFS,
         causing X-points to drift 95-236 mm when JOREK re-solved GS inside
         the first wall.

PASS CONDITION
    Run ``rebuild.main`` end-to-end with ``--ffprime-mode jshape-ref`` and
    ``--exterior-mode free-boundary --verify-jorek`` into a temp directory:
      A1  written eqdsk_new.dat is normal-style (normal=True, normal_wall=True)
      A2  written jorek_ffprime matches eqdsk_new['df2'] 1:1 on core (< 1e-3)
      A3  F(1) matches the reference vacuum toroidal field F_ref(1) (< 1e-5)
      A4  eqdsk_new X-point drift vs reference < 0.5 mm and symmetry < 1e-12
      A5  independent full-wall P2 JOREK-like GS solve (reading the actual
          written 4 files) keeps every X-point within < 1.5 mm of reference
      A6  near-axis FF' smoothing removes first-cell axis spikes cleanly and
          leaves psi_N >= psi_cut exact
      A7  first-wall JOREK dPSI safety limits are computed and reported
"""
from __future__ import print_function

import os
import shutil
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from eqdsk_gs_rebuild import gfile_io as io                # noqa: E402
from eqdsk_gs_rebuild import rebuild as RB                 # noqa: E402

REF = os.environ.get("EQDSK_REF", "")
TGT = os.path.join(ROOT, "examples", "synthetic_target.csv")


def main():
    if not REF or not os.path.isfile(REF):
        print("  SKIP: set EQDSK_REF to a readable g-file")
        return 77
    if not os.path.isfile(TGT):
        print("  SKIP: missing example target csv %s" % TGT)
        return 77

    print("=" * 84)
    print("RUNG 8 - end-to-end rebuild consistency + post-JOREK X-point stability")
    print("=" * 84)

    outdir = tempfile.mkdtemp(prefix="rung8_")
    try:
        rep = RB.main([
            "--reference", REF,
            "--target", TGT,
            "--outdir", outdir,
            "--ffprime-mode", "jshape-ref",
            "--exterior-mode", "free-boundary",
            "--f-anchor", "edge",
            "--verify-jorek",
        ])

        eq_path = rep["outputs"]["eqdsk"]
        ffp_path = rep["outputs"]["ffprime"]

        # A1: normal EQDSK style
        _, _, normal, normal_wall = io.get_eqdsk_style(eq_path)
        a1 = bool(normal and normal_wall)
        print("\n  A1  eqdsk style normal=%s normal_wall=%s ................. %s"
              % (normal, normal_wall, a1))

        # A2: jorek_ffprime matches eqdsk_new['df2'] 1:1 on core (psi_N <= 0.95)
        g_ref = io.read_eqdsk(REF)
        g_new = io.read_eqdsk(eq_path)
        fp = np.loadtxt(ffp_path)
        xn_eq = np.linspace(0.0, 1.0, int(g_new["nr"]))
        df2_on_fp = np.interp(fp[:, 0], xn_eq, g_new["df2"])
        mask = (fp[:, 0] <= 0.95) & (np.abs(df2_on_fp) > 1e-2 * np.max(np.abs(g_new["df2"])))
        ratio = float(np.median(fp[mask, 1] / df2_on_fp[mask]))
        a2 = abs(ratio - 1.0) < 1e-3
        print("  A2  jorek_ffprime / eqdsk_new.df2 = %.6f (must be 1.0) ... %s"
              % (ratio, a2))

        # A3: F(1) anchored to reference vacuum toroidal field
        f_edge_err = abs(float(g_new["f"][-1]) - float(g_ref["f"][-1])) / abs(float(g_ref["f"][-1]))
        a3 = f_edge_err < 1e-5
        print("  A3  F(1) rel err vs ref vacuum %.3e (< 1e-5) ........... %s"
              % (f_edge_err, a3))

        # A4: eqdsk_new X-point drift < 0.5 mm and symmetry preserved
        fb = rep["free_boundary"]
        max_eq_drift = max(dm["dist_mm"] for dm in fb["xpoint_drift_mm"].values())
        asym = fb["updown_asym"] if fb["updown_asym"] is not None else 0.0
        a4 = (max_eq_drift < 0.5) and (asym < 1e-12)
        print("  A4  eqdsk_new max X-drift %.3f mm (< 0.5) asym %.1e ...... %s"
              % (max_eq_drift, asym, a4))

        # A5: independent full-wall JOREK-like GS solve keeps X-points < 1.5 mm
        jv = rep["jorek_wall_verify"]
        max_j_drift = max(dm["dist_mm"] for dm in jv["drift_vs_ref_mm"].values())
        a5 = max_j_drift < 1.5
        print("  A5  post-JOREK wall-GS max X-drift %.3f mm (< 1.5) ....... %s"
              % (max_j_drift, a5))

        # A6: near-axis FF' smoothing eliminates axis jump & preserves psi_N >= psi_cut
        xn_u = np.linspace(0.0, 1.0, 129)
        ff_u = -0.30 - 0.10 * xn_u + 0.05 * xn_u ** 2
        ff_spiked = ff_u.copy()
        ff_spiked[0] = -0.09  # 3x axis spike like raw regular-grid bin 0
        ff_sm = RB.smooth_ffprime_axis(xn_u, ff_spiked, psi_cut=0.06)
        axis_err = abs(ff_sm[0] - ff_u[0]) / abs(ff_u[0])
        tail_err = float(np.max(np.abs(ff_sm[xn_u >= 0.06] - ff_u[xn_u >= 0.06])))
        df2_new = np.asarray(g_new["df2"], dtype=float)
        step0 = abs(df2_new[0] - df2_new[1]) / max(abs(df2_new[1]), 1e-12)
        a6 = (axis_err < 1e-3) and (tail_err == 0.0) and (step0 < 0.15)
        print("  A6  axis FF' smooth err=%.2e tail=%.1e df2_step0=%.3f ... %s"
              % (axis_err, tail_err, step0, a6))

        # A7: first-wall dPSI safety limits reported
        wl = rep.get("wall_dpsi_limits")
        a7 = (
            isinstance(wl, dict)
            and wl.get("psi_n_wall_max", 0.0) > 1.0
            and any(k in wl and wl[k]["dpsi_max"] > 0.0
                    for k in ("inner", "outer", "sol"))
        )
        print("  A7  wall dPSI limits reported (%s, n_strikes=%s) ......... %s"
              % (wl.get("topology") if wl else None,
                 wl.get("n_strikes") if wl else None, a7))

        ok = a1 and a2 and a3 and a4 and a5 and a6 and a7
        print("=" * 84)
        print("  RUNG 8 %s" % ("PASSED" if ok else "FAILED"))
        return 0 if ok else 1
    finally:
        shutil.rmtree(outdir, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
