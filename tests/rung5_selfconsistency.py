# -*- coding: utf-8 -*-
"""RUNG 5 - solve a fixed-boundary Grad-Shafranov problem and check it closes.

WHY THIS RUNG EXISTS
    Rungs 1-4 pin the *inputs and outputs*: the g-file reader, the operator,
    the contour, the unit conventions.  None of them exercises the SOLVER.
    This is the only rung where a psi field is actually produced by iteration,
    and it is what would catch a wrong weak form, a broken Dirichlet
    elimination or a Picard loop that converges to a trivial constant.

WHAT IT DOES
    Takes the reference g-file and re-solves its OWN equilibrium using its OWN
    ``dpr`` / ``df2`` on the LCFS domain, with the boundary value taken from
    the reference.  This is a "does the solver reproduce a known answer"
    problem: the reference field is an independent realisation of the same PDE.

    It is deliberately NOT a test that the reference can be matched to
    machine precision.  An EFIT g-file is a free-boundary, re-sampled
    least-squares fit; it is not the exact discrete solution of its own
    tabulated derivatives on this mesh.  (Measured: even with a control RHS
    built from the reference operator image, agreement saturates around 2e-4
    of Delta_psi and does not improve with a higher-order stencil.)  So the
    thresholds below are set where a correct solver lands, not at 1e-8.

PASS CONDITION
    A1  Picard converges (rel change < 1e-9)
    A2  PDE residual, relative to |rhs|, < 1e-6
    A3  Ip agrees with the reference's own xip to < 2%
    A4  Delta_psi reproduced to < 2%
    A5  the field matches the reference to < 2% of Delta_psi in rms
    A6  q on axis is within 10% of the reference q0
"""
from __future__ import print_function

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from eqdsk_gs_rebuild import contour as CT              # noqa: E402
from eqdsk_gs_rebuild import gfile_io as io             # noqa: E402
from eqdsk_gs_rebuild import gs_engine as E             # noqa: E402

REF = os.environ.get("EQDSK_REF", "")
LC = float(os.environ.get("EQDSK_LC", "0.03"))


def main():
    if not REF or not os.path.isfile(REF):
        print("  SKIP: set EQDSK_REF to a readable g-file")
        return 77

    print("=" * 84)
    print("RUNG 5 - fixed-boundary G-S on the LCFS domain, lc = %.3f m" % LC)
    print("=" * 84)

    g = io.read_eqdsk(REF)
    R, Z = np.asarray(g["R"], float), np.asarray(g["Z"], float)
    psi_ax = float(g["ssimag"])
    psi_bd = float(g["ssibry"])
    dpsi = psi_bd - psi_ax
    gref = (np.asarray(g["psirz"], float) - psi_ax) / dpsi

    poly = CT.contour_path(R, Z, gref, 1.0)
    if poly is None:
        print("  FAIL: no psi=ssibry contour in the reference")
        return 1
    if np.allclose(poly[0], poly[-1]):
        poly = poly[:-1]
    dom = E.LCFSDomain(poly, lc=LC)

    xn_tab = np.linspace(0.0, 1.0, int(g["nr"]))
    # CAREFUL: the solver wants the derivative with respect to psi_NORMALISED.
    # dpr is d/dpsi_phys, and psi_phys = psi_ax + psi_N*Delta_psi, so
    # d/dpsi_N = d/dpsi_phys * Delta_psi.  Keep everything in psi_N units here;
    # the engine divides by Delta_psi where it needs the physical value.
    dpr_n = np.asarray(g["dpr"], float) * dpsi
    df2_n = np.asarray(g["df2"], float) * dpsi

    print("  domain %d nodes / %d elements, area %.5f m2"
          % (dom.n, int(dom.mesh.t.shape[1]), dom.area))
    print("  Delta_psi = %.6e Wb/rad   xip = %.6e A" % (dpsi, g["xip"]))
    print("")

    # Project the reference psi_N onto the mesh nodes to build the initial guess.
    # ``dom.sample`` takes a NODAL vector on the domain (length dom.n); the
    # reference is a (nZ, nR) grid, so it must go through ``bilinear`` first.
    # (Passing the raw grid to ``dom.sample`` raises IndexError: index 129 is
    # out of bounds -- the "nodal" argument is not a general field sampler.)
    psn_nodes = np.clip(E.bilinear(R, Z, gref, dom.R, dom.Z), 0.0, 1.0)
    guess = E.make_guess(dom, psi_bd, dpsi, psn_nodes)

    # ``solve_fixed_boundary`` already returns the ``finish()`` package:
    # it is a dict, NOT a (psi, info) pair.
    sol = E.solve_fixed_boundary(dom, psi_bd, xn_tab, dpr_n, df2_n, guess,
                                 verbose=False)
    psi_sol = sol["psi"]
    psi_ax_sol = float(sol["psi_ax"])

    # ------------------------------------------------------------------ A1
    a1 = float(sol["change"]) < 1e-9
    print("  A1  Picard converged ............................. %s  iters=%s  change=%.3e"
          % (a1, sol["iters"], sol["change"]))

    # ------------------------------------------------------------------ A2
    a2 = float(sol["residual_rel"]) < 1e-6
    print("  A2  PDE residual rel %.3e  < 1e-6 .............. %s"
          % (sol["residual_rel"], a2))

    # ------------------------------------------------------------------ A3
    ip_ma, ip_ref_ma = float(sol["ip_ma"]), float(g["xip"]) / 1e6
    r_ip = abs(ip_ma - ip_ref_ma) / abs(ip_ref_ma)
    a3 = r_ip < 0.02
    print("  A3  Ip %.4f MA  vs reference %.4f MA  rel %.3e .... %s"
          % (ip_ma, ip_ref_ma, r_ip, a3))
    print("        (Ip split: pressure %.4f + FF' %.4f MA)"
          % (sol["ip_p"] / 1e6, sol["ip_f"] / 1e6))

    # ------------------------------------------------------------------ A4
    r_dp = abs(float(sol["dpsi"]) / dpsi - 1.0)
    a4 = r_dp < 0.02
    print("  A4  Delta_psi ratio %.6f  (rel %.3e) ............ %s"
          % (float(sol["dpsi"]) / dpsi, r_dp, a4))

    # ------------------------------------------------------------------ A5
    psn_sol = np.clip(sol["psi_n"], 0.0, 1.0)
    diff = np.abs(psn_sol - np.clip(psn_nodes, 0.0, 1.0))
    rms = float(np.sqrt(np.mean(diff ** 2)))
    a5 = rms < 0.02
    print("  A5  |psi_N - psi_N_ref| rms %.4e  < 0.02 ........ %s"
          % (rms, a5))

    # ------------------------------------------------------------------ A6
    # COMPARE LIKE WITH LIKE.  The reference ``q`` array is tabulated on
    # psi_N = linspace(0, 1, nr), so q[0] is ON AXIS.  My q_profile traces
    # levels 0.05..0.95 and CANNOT represent psi_N = 0 (the contour shrinks to
    # the axis point).  Comparing qv[2] (~psi_N 0.095) against q[0] gave 11% and
    # looked like a solver defect; comparing on the same psi_N gives ~0.3%.
    # Sampling position, not physics -- do not "fix" this by loosening the
    # tolerance.
    q_ref_tab = np.asarray(g["q"], float)
    q_ref_xn = np.linspace(0.0, 1.0, q_ref_tab.size)
    f_of_xn = E.f_from_ffprime(xn_tab, df2_n, float(g["f"][0]))
    xn_q, qv = E.q_profile(dom, psi_sol, psi_ax_sol, psi_bd, f_of_xn, n_psi=48)
    if qv is None or len(qv) < 3:
        print("  A6  q profile FAILED to build .................... False")
        a6 = False
    else:
        q_ref_at = np.interp(xn_q, q_ref_xn, q_ref_tab)
        r_q = float(np.max(np.abs(qv - q_ref_at) / np.maximum(np.abs(q_ref_at), 1e-30)))
        a6 = r_q < 0.02
        print("  A6  max |q - q_ref| / q_ref on the SAME psi_N grid ... %s"
              % a6)
        print("      rel max %.3e  (mean %.3e)  over %d levels psi_N %.3f..%.3f"
              % (r_q, float(np.mean(np.abs(qv - q_ref_at)
                                    / np.maximum(np.abs(q_ref_at), 1e-30)),
                            ), len(xn_q), xn_q[0], xn_q[-1]))
        print("      q(mine) " + " ".join("%.4f" % v for v in qv[:5])
              + "  ...  " + " ".join("%.4f" % v for v in qv[-2:]))
        print("      q(ref)  " + " ".join("%.4f" % v for v in q_ref_at[:5])
              + "  ...  " + " ".join("%.4f" % v for v in q_ref_at[-2:]))
        print("      q[0] on axis (ref) %.6f ; nearest traced level %.6f -> %.4f"
              % (q_ref_tab[0], xn_q[0], qv[0]))

    ok = a1 and a2 and a3 and a4 and a5 and a6
    print("")
    print("=" * 84)
    print("  RUNG 5 %s" % ("PASSED" if ok else "FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
