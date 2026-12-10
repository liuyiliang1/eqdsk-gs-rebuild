# -*- coding: utf-8 -*-
"""RUNG 2 - the Delta* operator converges at second order on a manufactured solution.

WHY THIS RUNG EXISTS
    The whole solver rests on ONE operator: ``int (grad psi . grad v)/R``.
    Get it wrong -- most memorably drop the ``1/R`` on both sides because
    "it cancels" -- and the code still runs, still converges, still produces a
    smooth-looking equilibrium, and is wrong everywhere.  A manufactured
    solution is the only cheap way to tell the difference.

THE MANUFACTURED FIELD
        psi   = c1 R^2 + c2 Z^2 + c3 R^4
        Delta*psi = R d/dR[(1/R) dpsi/dR] + d2psi/dZ2
                  = 8 c3 R^2 + 2 c2
    ``Delta*(R^2) = 0`` exactly -- that is the homogeneous mode, and it is also
    why a constant boundary value admits the trivial solution psi = const.
    Keeping c1 nonzero therefore also checks that the solver is not free to
    drop the homogeneous part.

    Weak form actually assembled:   a(psi,v) = -int (Delta*psi)/R * v dA
    so the load handed to ``LinearForm`` is ``-(2 c2 + 8 c3 R^2)/R * v``.
    The ``1/R`` on the load is REQUIRED and is the thing most likely to be
    "simplified" away.

PASS CONDITION
    finest relative L2 error < 1e-3  AND  every observed convergence rate > 1.8.
    With P1 triangles on a ~uniform mesh the theoretical rate is 2.0.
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
from eqdsk_gs_rebuild import gs_fem as F                # noqa: E402

REF = os.environ.get("EQDSK_REF", "")


def polygon_area(p):
    return abs(0.5 * float(np.sum(p[:, 0] * np.roll(p[:, 1], -1)
                            - np.roll(p[:, 0], -1) * p[:, 1])))


def analytic_boundary(n=240, r0=1.35, a=0.50, kappa=1.60, delta=0.30):
    """A D-shaped closed contour, used when no g-file is available.

    This rung tests the OPERATOR, not the equilibrium, so any closed contour that
    keeps R > 0 and admits a mesh will do.  R0/a/kappa/delta are Miller-like:
        R = r0 + a cos(theta + delta sin theta),  Z = a kappa sin(theta).
    """
    th = np.linspace(0.0, 2.0 * np.pi, int(n), endpoint=False)
    rr = r0 + a * np.cos(th + delta * np.sin(th))
    zz = a * kappa * np.sin(th)
    return np.column_stack([rr, zz])


def main():
    import scipy.sparse.linalg as spla

    print("=" * 82)
    print("RUNG 2 - manufactured solution, Delta*psi = 2 c2 + 8 c3 R^2")
    print("=" * 82)

    if REF and os.path.isfile(REF):
        g = io.read_eqdsk(REF)
        R, Z = np.asarray(g["R"], float), np.asarray(g["Z"], float)
        ax, bd = float(g["ssimag"]), float(g["ssibry"])
        gref = (np.asarray(g["psirz"], float) - ax) / (bd - ax)
        poly = CT.contour_path(R, Z, gref, 1.0)
        if poly is None:
            print("  FAIL: could not extract the psi=ssibry contour from the reference")
            return 1
        if np.allclose(poly[0], poly[-1]):
            poly = poly[:-1]
        origin = "psi=ssibry contour of the reference"
    else:
        # No g-file: this rung does not need one.  The operator is exercised on a
        # manufactured field over any reasonable domain; only R > 0 matters.
        print("  no EQDSK_REF -> analytic D-shaped boundary (the g-file is not needed here)")
        poly = analytic_boundary()
        origin = "analytic D-shaped boundary"

    print("  domain = %s, %d vertices, area %.5f m2"
          % (origin, poly.shape[0], polygon_area(poly)))

    c1, c2, c3 = 0.30, -0.90, 0.020

    print("")
    print("  %8s %9s %9s %11s %13s %13s %8s" % (
        "lc", "n_nodes", "n_elem", "area", "abs L2", "rel L2", "rate"))

    rows = []
    for lc in (0.20, 0.10, 0.05, 0.025):
        mesh, bnd = F.mesh_polygon(poly, lc)
        basis, K, D = F.assemble_gs(mesh, bnd)
        N = basis.N

        xr = np.asarray(mesh.p[0], float)
        zr = np.asarray(mesh.p[1], float)
        psi_c = c1 * xr ** 2 + c2 * zr ** 2 + c3 * xr ** 4

        # RHS of the weak form: -Delta*psi / R  (Delta*psi = 2 c2 + 8 c3 R^2)
        nodal_load = -(2.0 * c2 + 8.0 * c3 * xr ** 2) / xr
        b = F.assemble_load(basis, nodal_load)
        u = F.solve_dirichlet(K, np.asarray(b, float), D, psi_c[D])

        err_vec = u - psi_c
        abs_l2 = np.sqrt(float(F.assemble_l2_error(basis, u, psi_c) ** 2))
        rel_l2 = abs_l2 / np.sqrt(float(F.assemble_l2_error(basis, psi_c,
                                                             np.zeros_like(psi_c)) ** 2))

        rate = float("nan")
        if rows:
            rate = float(np.log(rows[-1][2] / abs_l2) / np.log(rows[-1][1] / lc))
        rows.append((lc, lc, abs_l2, rel_l2, rate))

        print("  %8.4f %9d %9d %11.5f %13.4e %13.4e %8s" % (
            lc, mesh.p.shape[1], mesh.t.shape[1], F.area(basis), abs_l2, rel_l2,
            "" if not np.isfinite(rate) else "%7.2f" % rate))

    poly_a = polygon_area(poly)
    dom_a = F.area(basis)
    area_rel = abs(dom_a - poly_a) / poly_a
    print("")
    print("  polygon area %.5f m2   meshed (finest) %.5f m2   rel %.3e"
          % (poly_a, dom_a, area_rel))

    rates = [r[4] for r in rows[1:] if np.isfinite(r[4])]
    final_rel = rows[-1][3]
    a1 = final_rel < 1e-3
    a2 = min(rates) > 1.8
    a3 = area_rel < 1e-3

    print("")
    print("  ASSERT 1  finest rel L2 = %.4e  < 1e-3         -> %s"
          % (final_rel, a1))
    print("  ASSERT 2  min observed rate = %.2f  > 1.8      -> %s"
          % (min(rates), a2))
    print("  ASSERT 3  domain area rel err = %.3e < 1e-3    -> %s"
          % (area_rel, a3))
    print("")
    ok = a1 and a2 and a3
    print("  RUNG 2 %s" % ("PASSED" if ok else "FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
