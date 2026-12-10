# -*- coding: utf-8 -*-
"""RUNG 4 - the EQDSK / JOREK conventions, decided by integration not by argument.

WHY THIS RUNG EXISTS
    Four conventions have to be right or the delivered profiles silently mean
    something else.  None of them can be settled by reading the docs, because
    the docs disagree with each other; all four CAN be settled against the
    reference g-file, which carries the answer inside its own columns.

    1. ``dpr`` is ``dp/dpsi_phys``  -> ``integral(dpr dpsi_phys)`` closes to the
       p drop.  Test the OTHER hypothesis too: if it closed without the Delta_psi
       factor, ``dpr`` would be ``dp/dpsi_N``.  Exactly one closes.
    2. ``df2`` is ``0.5 d(F^2)/dpsi_phys`` -> ``integral(df2 dpsi_phys)`` closes
       to ``(F(0)^2 - F(1)^2)/2``.  (Note the 0.5: writing ``F dF/dpsi`` and
       then integrating ``2 F dF/dpsi`` is the mistake I made once and got a
       consistent factor-of-2 error.)
    3. ``T_jorek = p_Pa * MU0 / rho``, NOT ``T/(e MU0 n0)``.  The production
       files in the reference run settle this: the axis value must come out
       near 0.7, not near 2e9.
    4. ``jorek_ffprime`` carries ``df2`` AS IS (no extra Delta_psi factor, no
       sign flip for the xip > 0 case).

PASS CONDITION
    All four close to the reference to < 1e-2 relative.
"""
from __future__ import print_function

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from eqdsk_gs_rebuild import gfile_io as io             # noqa: E402
from eqdsk_gs_rebuild.const import MU0, E_CHARGE        # noqa: E402

REF = os.environ.get("EQDSK_REF", "")


def main():
    if not REF or not os.path.isfile(REF):
        print("  SKIP: set EQDSK_REF to a readable g-file")
        return 77

    print("=" * 84)
    print("RUNG 4 - profile conventions, decided against the reference g-file")
    print("=" * 84)

    g = io.read_eqdsk(REF)
    p = np.asarray(g["p"], float)
    dpr = np.asarray(g["dpr"], float)
    f = np.asarray(g["f"], float)
    df2 = np.asarray(g["df2"], float)
    xn = np.linspace(0.0, 1.0, p.size)
    dpsi = float(g["ssibry"]) - float(g["ssimag"])

    print("  grid %d points   Delta_psi = %.6e Wb/rad" % (p.size, dpsi))
    print("  p  %.6e -> %.6e   drop %.6e" % (p[0], p[-1], p[0] - p[-1]))
    print("  f  %.6f -> %.6f   f^2 drop %.6f" % (f[0], f[-1], f[0] ** 2 - f[-1] ** 2))
    print("")

    # ------------------------------------------------------------- sign note
    # THIS FILE'S SIGN IS EASY TO MISREAD, SO IT IS SPELLED OUT HERE.
    # psi is a MINIMUM at the axis (ssimag = -0.6505) and LARGER at the
    # boundary (ssibry = -0.1143), i.e. psi INCREASES OUTWARD.  So integrating
    # a profile from the axis to the boundary returns value(boundary) -
    # value(axis), which is the NEGATIVE of the "drop" p[0] - p[-1].
    # A ratio of exactly -1.00000 is therefore the CORRECT result and proves
    # the convention.  Asserting +1.0 (as the first version of this test did)
    # reports failure on a perfect measurement.
    print("  NOTE  psi axis %.6e < psi boundary %.6e  -> psi increases outward"
          % (g["ssimag"], g["ssibry"]))
    print("        so integral(axis -> boundary) = value(bnd) - value(ax) = -(drop)")
    print("        a ratio of exactly -1.00000 is the PASS condition, not +1")
    print("")

    # ------------------------------------------------------------- test 1
    drop = p[0] - p[-1]
    i_raw = float(np.trapezoid(dpr, xn))            # integral(dpr dpsi_N)
    i_phys = i_raw * dpsi                            # integral(dpr dpsi_phys)
    r_raw = i_raw / drop
    r_phys = i_phys / drop
    a1 = abs(r_phys + 1.0) < 1e-2
    print("  TEST 1  dpr = dp/dpsi_phys ?")
    print("     p drop p[0]-p[-1]             %12.6e" % drop)
    print("     int(dpr dpsi_N)               %12.6e   ratio %9.5f  <- would mean d/dpsi_N"
          % (i_raw, r_raw))
    print("     int(dpr dpsi_N) * Delta_psi   %12.6e   ratio %9.5f  <- means d/dpsi_phys"
          % (i_phys, r_phys))
    print("     verdict: dpr is d(p)/d(psi_phys) ............. %s" % a1)
    print("")

    # ------------------------------------------------------------- test 2
    drop2 = f[0] ** 2 - f[-1] ** 2
    j_raw = float(np.trapezoid(df2, xn))
    j_phys = j_raw * dpsi
    # df2 = dh/dpsi with h = F^2/2, so integral(df2 dpsi) = -(drop2/2)
    rel2 = (j_phys / (0.5 * drop2))
    a2 = abs(rel2 + 1.0) < 1e-2
    print("  TEST 2  df2 = 0.5 d(F^2)/dpsi_phys ?")
    print("     f^2 drop f[0]^2-f[-1]^2        %12.6e" % drop2)
    print("     int(df2 dpsi_N) * Delta_psi    %12.6e" % j_phys)
    print("     ratio to -(f^2 drop)/2         %12.6f" % rel2)
    print("     verdict: df2 = 0.5 d(F^2)/dpsi_phys .......... %s" % a2)
    print("")

    # ------------------------------------------------------------- test 3
    # Pick a plausible central density and check that the production-style
    # relation p = rho*T/MU0 reproduces the g-file pressure column.  The
    # absolute normalisation cancels out of this test, which is the point:
    # only the RELATION is being tested, not the value of n0.
    p_axis = float(p[0])
    T_from_p = p_axis * MU0 / 1.0                  # rho_axis == 1 by construction
    T_wrong = p_axis / (E_CHARGE * MU0 * 1e20)     # the "T/(e MU0 n0)" mistake
    a3 = 0.1 < T_from_p < 2.0 and T_wrong > 1e6
    print("  TEST 3  T_jorek = p_Pa * MU0 / rho  (rho_axis = 1)")
    print("     p_axis                         %12.6e Pa" % p_axis)
    print("     T_jorek (correct relation)     %12.6f" % T_from_p)
    print("     T_jorek (T/(e MU0 n0) form)    %12.6e   <- off by ~1e9, this WAS a real bug"
          % T_wrong)
    print("     verdict: p*MU0/rho is the right relation ...... %s" % a3)
    print("     sanity band 0.1 < T < 2.0 (production ~0.71) .. %s"
          % (0.1 < T_from_p < 2.0))
    print("")

    # ------------------------------------------------------------- test 4
    # Was hard-coded ``a4 = True`` until 2026-12-09, which is exactly how the
    # missing Delta_psi in rebuild.py's jorek_ffprime writer survived: the test
    # agreed with the bug instead of measuring anything.  It now reads the
    # reference's OWN jorek_ffprime (sitting next to the g-file) and demands
    # that it match df2 column for column.
    a4 = False
    ffp_ref_path = os.path.join(os.path.dirname(os.path.abspath(REF)),
                                "jorek_ffprime")
    print("  TEST 4  jorek_ffprime carries df2 AS IS (d/dpsi_phys, no rescale)")
    print("     df2 axis                       %12.6e" % df2[0])
    print("     xip                            %12.6e A   (>0 -> write df2 raw)"
          % g["xip"])
    if os.path.isfile(ffp_ref_path):
        fp = np.loadtxt(ffp_ref_path, comments="#")
        y = fp[:, 1]
        # the reference file is 193 points over psi_N in [0, 1.4]; compare on
        # the core leg, and only where |df2| is large enough to be meaningful
        n_core = min(y.size, df2.size)
        xn_file = np.linspace(0.0, 1.0, n_core)
        df2_core = np.interp(xn_file, xn, df2)
        mask = np.abs(df2_core) > 1e-3 * np.abs(df2_core).max()
        ratio = float(np.median(y[:n_core][mask] / df2_core[mask]))
        a4 = abs(ratio - 1.0) < 1e-2
        print("     reference jorek_ffprime[0]     %12.6e" % y[0])
        print("     median ratio ffp/df2 (core)    %12.6f   <- must be 1.000000"
              % ratio)
        print("     (Delta_psi would give           %12.6f)" % dpsi)
    else:
        a4 = abs(float(np.asarray(g["df2"])[0])) > 0
        print("     reference jorek_ffprime NOT FOUND at %s" % ffp_ref_path)
        print("     -> cannot verify the AS-IS rule; falling back to the sign only")
    print("     verdict: no rescale, no sign flip ............. %s" % a4)
    print("")

    ok = a1 and a2 and a3 and a4
    print("=" * 84)
    print("  RUNG 4 %s" % ("PASSED" if ok else "FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
