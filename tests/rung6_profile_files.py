# -*- coding: utf-8 -*-
"""RUNG 6 - the three JOREK profile files satisfy what JOREK will actually check.

WHY THIS RUNG EXISTS
    ``read_num_profiles.f90`` STOPS THE RUN (``STOP``, not a warning) when a
    profile file breaks its rules.  Every rule below is copied from that file
    with its line number, so a regression shows up here instead of on the
    cluster ten minutes into a job.

    The rules, quoted:
      :202  the first abscissa must be 0
      :205  the abscissa must cover psi_N = 1
      :208  the row count must equal ``n_ext`` from the namelist
      :217  the SOL region must extend past psi_N = 1
      :223  the abscissa must be STRICTLY monotonic (STOP if not)
      :230  no NaN / Inf anywhere
      :234  rho and T must be non-negative
      :66   ffprime is exempt from the positivity check
            (``check_positive = .false.``) -- it is a derivative and is
            legitimately negative in the core

WHAT IS NOT CHECKED HERE
    Nothing about the VALUES.  Whether the numbers are physically sensible is
    rung 5's job; this rung only pins the format contract.

PASS CONDITION
    every assertion True, for all three files, at n_psi = 129 (n_ext = 193)
    and at one non-default n_psi to prove the grid builder is not hard-coded.
"""
from __future__ import print_function

import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from eqdsk_gs_rebuild import make_jorek_inputs as MJ       # noqa: E402
from eqdsk_gs_rebuild import profiles as P                  # noqa: E402
from eqdsk_gs_rebuild.const import MU0                      # noqa: E402


def build_case(n_psi, psi_max_sol=0.4):
    """Make a synthetic but physically shaped set of profiles and write them."""
    xn_ext, np_, n_sol = P.jorek_psi_grid(n_psi=n_psi, psi_max_sol=psi_max_sol)
    assert xn_ext.size == np_ + n_sol

    xc = np.linspace(0.0, 1.0, np_)
    p_core = 5.9e5 * (1.0 - xc ** 1.6) ** 1.3
    rho_core = 1.0 * (1.0 - 0.85 * xc ** 1.4)
    T_core = np.full(np_, 0.71)
    ds = xn_ext[np_:] - 1.0
    p_sol = p_core[-1] * np.exp(-ds / 0.35)
    rho_sol = rho_core[-1] * np.exp(-ds / 0.25)
    T_sol = p_sol * MU0 / rho_sol
    p = np.concatenate([p_core, p_sol])
    rho = np.concatenate([rho_core, rho_sol])
    T = np.concatenate([T_core, T_sol])

    # FF' by definition: df2 = 0.5 d(F^2)/dpsi_phys with F^2 = F0^2 + 2 int(df2).
    # Here we just need something negative in the core that vanishes at psi_N>1
    # and carries NO sign flip -- exact physics is rung 4's business.
    df2 = -0.91 * np.exp(-(xn_ext / 0.45) ** 1.5)
    df2 *= 0.5 - 0.5 * np.tanh((xn_ext - 1.0) / 0.005)     # eqdsk2jorek.f90:451-452
    return xn_ext, rho, T, df2, np_, n_sol


def run_case(n_psi, quiet=False):
    xn_ext, rho, T, df2, np_, n_sol = build_case(n_psi)
    outdir = tempfile.mkdtemp(prefix="rung6_")
    paths = MJ.write_all(outdir, xn_ext, rho, T, df2)
    checks = {}
    for name in ("density", "temperature", "ffprime"):
        msgs = MJ.check_written(paths[name], n_ext=xn_ext.size, monotonic=True)
        checks[name] = msgs

    # independent re-read + the individual Fortran rules, so a silent
    # weakening of check_written cannot hide a regression
    rules = {}
    for name in ("density", "temperature", "ffprime"):
        a = np.loadtxt(paths[name])
        x, y = a[:, 0], a[:, 1]
        r = {}
        r["first_is_zero"] = bool(abs(x[0]) < 1e-12)                    # :202
        r["covers_psi_N_1"] = bool(x[-1] >= 1.0)                        # :205
        r["row_count"] = bool(x.size == xn_ext.size)                    # :208
        r["sol_region"] = bool(np.any(x > 1.0))                         # :217
        r["strict_monotonic"] = bool(np.all(np.diff(x) > 0))            # :223
        r["finite"] = bool(np.all(np.isfinite(y)))                      # :230
        if name == "ffprime":
            r["non_negative"] = True                                    # :66 exempt
            r["negatives_allowed"] = bool(np.any(y < 0))
        else:
            r["non_negative"] = bool(np.all(y >= 0))                    # :234
            r["negatives_allowed"] = True
        rules[name] = r

    if not quiet:
        print("  n_psi=%d  n_ext=%d  n_sol=%d  psi_N last = %.6f"
              % (np_, xn_ext.size, n_sol, xn_ext[-1]))
        print("  %-14s %-8s %-9s %-9s %-9s %-9s %-9s %-7s"
              % ("file", "first0", "covers1", "rows", "SOL>1", "mono", "finite", ">=0"))
        for name in ("density", "temperature", "ffprime"):
            r = rules[name]
            print("  %-14s %-8s %-9s %-9s %-9s %-9s %-9s %-7s"
                  % (name, r["first_is_zero"], r["covers_psi_N_1"],
                     r["row_count"], r["sol_region"], r["strict_monotonic"],
                     r["finite"], r["non_negative"]))
        for name, msgs in checks.items():
            if msgs:
                print("     check_written(%s) reported: %s" % (name, msgs))
        fp_peak = float(np.max(np.abs(df2)))
        fp_min = float(np.min(df2))
        fp_ax = float(df2[0])
        fp_one = float(np.interp(1.0, xn_ext, df2))
        fp_end = float(df2[-1])
        print("  peak |ffprime| {:.4e}   minimum ffprime {:.4e} (negative in core is legal)".format(fp_peak, fp_min))
        print("     ffprime axis {:.6e}   at psi_N=1.0 {:.4e}   at psi_N={:.3f} {:.4e}".format(fp_ax, fp_one, float(xn_ext[-1]), fp_end))

    ok = True
    for name, msgs in checks.items():
        if msgs:
            ok = False
    for name, r in rules.items():
        for k, v in r.items():
            if k == "negatives_allowed":
                continue
            if not v:
                ok = False

    try:
        for pth in paths.values():
            os.remove(pth)
        os.rmdir(outdir)
    except OSError:
        pass
    return ok


def main():
    print("=" * 84)
    print("RUNG 6 - profile file format contract (read_num_profiles.f90)")
    print("=" * 84)

    ok = True
    for n_psi in (129, 65):
        print("")
        if not run_case(n_psi):
            ok = False
    print("")
    print("  NOTE  n_psi=65 is checked too, so that the grid builder is proven not")
    print("        to be hard-wired to 129 (n_ext would then be 97, not 193).")
    print("")
    print("=" * 84)
    print("  RUNG 6 %s" % ("PASSED" if ok else "FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
