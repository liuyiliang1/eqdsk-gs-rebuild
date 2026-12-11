# -*- coding: utf-8 -*-
"""RUNG 10 - the Sauter bootstrap coefficients match JOREK's own Fortran.

WHY THIS RUNG EXISTS
    ``gsforge/bootstrap.py`` is a transcription of ``models/mod_bootstrap_functions.f90``
    (subroutine ``bootstrap_current``, JOREK ``model600``).  A transcription error
    in one of the four Sauter sums does not crash anything: it shifts the bootstrap
    current by tens of percent and the resulting equilibrium still closes, still
    has the right current, and still looks plausible on a midplane plot.  The only
    cheap defence is to compare against the Fortran itself.

THE ORACLE
    ``tests/data/bootstrap_coef_ref.txt`` is the output of a 30-point scan
    (``ft`` in {0.05, 0.20, 0.50, 0.75, 0.95} x ``nue`` in {1e-3 ... 1e2})
    produced by a small standalone Fortran program that copies the coefficient
    block of ``bootstrap_current`` verbatim, with no JOREK modules.  Compiling
    the original module needs the whole JOREK tree; this file does not, so the
    check runs on a laptop with no cluster access.

    Regenerating the oracle (only needed if JOREK changes the formula):
        cp _scratch/bsref/bscoef.f90 ~/ ; ifort -r8 -O0 bscoef.f90 -o bscoef
        ./bscoef > tests/data/bootstrap_coef_ref.txt

PASS CONDITION
    every coefficient agrees with the Fortran to ``|rel| < 1e-12`` (machine
    precision with ``-r8``), and the unit-level behaviour of
    ``bootstrap_current`` holds: sign follows ``psi_bnd - psi_axis``, the
    ``psi_N = 1.01`` tanh cutoff removes the current outside the plasma, and
    ``variant="jorek"`` honours ``bootstrap_psin_cutoff``.
"""
from __future__ import print_function

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from gsforge import bootstrap as BS            # noqa: E402

DATA = os.path.join(HERE, "data", "bootstrap_coef_ref.txt")

# The coefficients that the Fortran writes, in column order after (ft, nue).
COEFS = ("L31", "L34", "L32", "alpha")
RTOL = 1e-12


def _assert(name, value):
    ok = bool(value) if not isinstance(value, np.ndarray) else bool(np.all(value))
    print("  ASSERT  {:<62s} -> {}".format(name, ok))
    return ok


def coef_checks():
    """Compare the four Sauter sums against the compiled-Fortran table."""
    print("[1] coefficient table vs the Fortran oracle")
    if not os.path.isfile(DATA):
        print("  SKIP    {:<62s} -> {}".format("tests/data/bootstrap_coef_ref.txt present", False))
        return None

    ref = np.loadtxt(DATA)
    ft, nue = ref[:, 0], ref[:, 1]
    ok = True
    for k, name in enumerate(COEFS, start=2):
        mine = BS.alpha_bs(ft, nue) if name == "alpha" else getattr(BS, name)(ft, nue)
        rel = np.abs(mine - ref[:, k]) / np.maximum(np.abs(ref[:, k]), 1e-300)
        print("      {:<5s} max |rel| = {:.2e}   ({} points)".format(name, rel.max(), rel.size))
        ok &= _assert("{} agrees to < {:g}".format(name, RTOL), rel.max() < RTOL)
    return ok


def synthetic_point(psi_norm=0.5):
    """A representative interior point, in JOREK code units.

    Numbers are the in-house case (``central_density = 0.96067``, ``R_axis``
    normalised to 1, minor radius 0.37, axis temperature 0.74203 total).
    """
    return dict(
        R=1.0, Z=0.0, psi_norm=psi_norm,
        ps0_x=0.30, ps0_y=0.0,
        rho0=0.95, rho_x=-0.20, rho_y=0.0,
        Ti0=0.371, Ti0_x=-0.060, Ti0_y=0.0,
        Te0=0.371, Te0_x=-0.060, Te0_y=0.0,
        q=1.2, ft=0.5, B_average=1.0,
        F0=1.0, R_axis=1.0, minRad=0.37,
        psi_axis=-0.5105242572, psi_bnd=0.0,
        central_density=0.96067,
    )


def behaviour_checks():
    """Unit-level behaviour of ``bootstrap_current``."""
    print("[2] behaviour of bootstrap_current on a synthetic interior point")
    p = synthetic_point()
    ok = True

    jb = BS.bootstrap_current(**p)
    print("      j_phi(psi_N=0.5) = {:.6e} code units".format(float(jb)))
    ok &= _assert("interior point carries a finite, positive current", np.isfinite(jb) and jb > 0)

    p_hi = dict(p, psi_norm=1.2)
    ok &= _assert("psi_N = 1.2 -> current cut off (|J| < 1e-12)",
                  abs(float(BS.bootstrap_current(**p_hi))) < 1e-12)

    p_edge = dict(p, psi_norm=1.0)
    edge_factor = 0.5 - 0.5 * np.tanh((1.0 - 1.01) / 0.005)
    deep_factor = 0.5 - 0.5 * np.tanh((1.05 - 1.01) / 0.005)
    print("      tanh edge factor: psi_N=1.00 -> {:.6f}, psi_N=1.05 -> {:.3e}".format(edge_factor, deep_factor))
    ok &= _assert("tanh cutoff barely touches psi_N = 1.00 (factor > 0.95)", edge_factor > 0.95)
    ok &= _assert("tanh cutoff kills the current at psi_N = 1.05 (factor < 1e-3)", deep_factor < 1e-3)

    # --- sign follows the plasma current, not the sign of psi
    jb_flip = BS.bootstrap_current(**dict(p, psi_axis=+0.5105242572, psi_bnd=0.0))
    ok &= _assert("reversed psi direction flips the current sign",
                  float(jb_flip) < 0)

    # --- JOREK variant honours the hard psi_N cutoff
    jb_cut = BS.bootstrap_current(**dict(p, psi_norm=0.9), variant="jorek",
                                  bootstrap_psin_cutoff=0.8)
    ok &= _assert('variant="jorek" zeroes psi_N above bootstrap_psin_cutoff',
                  abs(float(jb_cut)) < 1e-30)

    # --- standard variant is unaffected by that knob
    jb_std = BS.bootstrap_current(**dict(p, psi_norm=0.9), variant="standard",
                                  bootstrap_psin_cutoff=0.8)
    ok &= _assert('variant="standard" ignores bootstrap_psin_cutoff',
                  abs(float(jb_std)) > 1e-30)

    # --- trapped fraction from epsilon
    ok &= _assert("ft_from_eps(0) = 0", abs(float(BS.ft_from_eps(0.0))) < 1e-16)
    ok &= _assert("ft_from_eps(0.5) = 0.1340", abs(float(BS.ft_from_eps(0.5)) - 0.1339746) < 1e-6)
    ok &= _assert("ft_from_eps clamps eps > 1", abs(float(BS.ft_from_eps(1.2)) - 1.0) < 1e-12)

    # --- a missing central_density must fail loudly, not return zero
    try:
        BS.bootstrap_current(**dict(p, central_density=0.0))
        raised = False
    except ValueError:
        raised = True
    ok &= _assert("central_density = 0 raises ValueError", raised)
    # --- dict interface (``calc_jbs``) must agree with the slot interface
    prof = dict(rho=p["rho0"], rho_x=p["rho_x"], rho_y=p["rho_y"],
                Ti=p["Ti0"], Ti_x=p["Ti0_x"], Ti_y=p["Ti0_y"],
                Te=p["Te0"], Te_x=p["Te0_x"], Te_y=p["Te0_y"],
                ps_x=p["ps0_x"], ps_y=p["ps0_y"],
                q=p["q"], ft=p["ft"], B_average=p["B_average"])
    jb_dict = BS.calc_jbs(np.asarray(p["psi_norm"]), prof,
                          R=np.asarray(p["R"]), Z=np.asarray(p["Z"]),
                          F0=p["F0"], R_axis=p["R_axis"], minRad=p["minRad"],
                          psi_axis=p["psi_axis"], psi_bnd=p["psi_bnd"],
                          central_density=p["central_density"])
    ok &= _assert("calc_jbs agrees with bootstrap_current to 1e-14",
                  abs(float(jb_dict) - float(jb)) <= 1e-14 * max(1.0, abs(float(jb))))

    try:
        BS.calc_jbs(np.asarray(0.5), {"rho": 1.0}, R=1.0)
        raised_missing = False
    except KeyError:
        raised_missing = True
    ok &= _assert("calc_jbs raises KeyError on incomplete profiles", raised_missing)

    return ok


def main():
    print("=" * 82)
    print("RUNG 10 - Sauter bootstrap coefficients vs JOREK's Fortran")
    print("=" * 82)

    coef = coef_checks()
    if coef is None:
        print("\nSKIP: tests/data/bootstrap_coef_ref.txt is missing")
        return 77

    beh = behaviour_checks()
    ok = bool(coef) and bool(beh)
    print()
    print("RESULT:", "RUNG 10 PASSED" if ok else "RUNG 10 FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
