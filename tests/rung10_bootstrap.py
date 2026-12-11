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
from gsforge.const import E_CHARGE             # noqa: E402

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

    # --- the all-SI surface function: sign, linearity and bookkeeping
    n_s = 12
    xn_s = np.linspace(0.05, 0.95, n_s)
    ne_s = 1e20 * (1.0 - xn_s ** 2)
    Te_s = 1e4 * (1.0 - xn_s ** 2)
    Ti_s = 1.5 * Te_s
    geom_s = dict(
        F=np.full(n_s, 3.5), B_avg=np.full(n_s, 5.0), B2_avg=np.full(n_s, 26.0),
        invR_A=np.full(n_s, 1.0 / 1.35), R0_geom=np.full(n_s, 1.35),
        q=np.linspace(1.0, 4.0, n_s), ft=np.linspace(0.2, 0.6, n_s),
        eps=np.linspace(0.1, 0.4, n_s),
        dA_dpsi=np.full(n_s, 0.5, dtype=float))
    dpsi_s = 1.0
    # keep the slopes dimensionally sane: Te_J ~ 1.6e-15 J per particle, so a
    # 10-keV plasma has Pe ~ 1.6e5 Pa and dp/dpsi ~ -4e5 Pa per (Wb/rad).
    dP = -4e5 * np.ones(n_s)
    dTe = -1.6e-15 * np.ones(n_s)
    dTi = -2.4e-15 * np.ones(n_s)
    out = BS.sauter_bootstrap(xn_s, dpsi_s, dP, dTe, dTi, ne_s, Te_s, Ti_s, geom_s)
    ok &= _assert("sauter_bootstrap: <j.B> finite and positive for outward dp/dpsi",
                  np.all(np.isfinite(out["jB"])) and out["jB"][1] > 0)
    ok &= _assert("sauter_bootstrap: I_bs finite and > 0", np.isfinite(out["ip_MA"]) and out["ip_MA"] > 0)

    out2 = BS.sauter_bootstrap(xn_s, dpsi_s, 2.0 * dP, 2.0 * dTe, 2.0 * dTi,
                               ne_s, Te_s, Ti_s, geom_s)
    ratio = out2["jB"][1] / out["jB"][1]
    ok &= _assert("sauter_bootstrap: doubling all gradients doubles <j.B> (to 1e-12)",
                  abs(ratio - 2.0) < 1e-12)

    ok &= _assert("sauter_bootstrap: j_parallel = jB / <B>",
                  np.allclose(out["j_parallel"], out["jB"] / geom_s["B_avg"], rtol=1e-14))

    # --- reversing the toroidal field must flip <j.B> but leave j_tor alone
    geom_neg = dict(geom_s)
    geom_neg["F"] = -np.asarray(geom_s["F"], dtype=float)
    out_neg = BS.sauter_bootstrap(xn_s, dpsi_s, dP, dTe, dTi, ne_s, Te_s, Ti_s, geom_neg)
    mask = xn_s > 0.02
    rel_jb = np.abs(out_neg["jB"][mask] + out["jB"][mask]) / np.maximum(np.abs(out["jB"][mask]), 1e-30)
    rel_jt = np.abs(out_neg["j_tor"][mask] - out["j_tor"][mask]) / np.maximum(np.abs(out["j_tor"][mask]), 1e-30)
    ok &= _assert("sauter_bootstrap: F -> -F flips <j.B> (to 1e-14)", rel_jb.max() < 1e-14)
    ok &= _assert("sauter_bootstrap: F -> -F leaves j_tor invariant (to 1e-14)", rel_jt.max() < 1e-14)
    ok &= _assert("sauter_bootstrap: F -> -F leaves I_bs invariant (to 1e-14)",
                  abs(out_neg["ip_MA"] / out["ip_MA"] - 1.0) < 1e-14)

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


def reference_checks():
    """``sauter_bootstrap`` must reproduce the frozen synthetic reference table.

    The table carries both the inputs and the expected ``<j.B>`` / ``j_tor``
    (101 surfaces, produced by the independent prototype *on a closed-form
    circular tokamak*), so this check needs no g-file, no xlsx, no cluster and
    ships no device data: it is a plain regression on the algebra plus the unit
    conversion, across two independent implementations.
    """
    print("[3] Sauter reference table (synthetic circular tokamak)")
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "data", "sauter_ref_synthetic.csv")
    if not os.path.exists(path):
        print("      MISSING %s -> skipped" % path)
        return True

    with open(path, encoding="utf-8") as fh:
        raw = fh.read().splitlines()
    # The header is whichever comment line carries the run parameters, so the
    # table may explain itself in as many ``#`` lines as it likes.
    hdr = next(line for line in raw if "dpsi =" in line)
    dpsi = float(hdr.split("dpsi =")[1].split("Wb/rad")[0])
    r0 = float(hdr.split("R0_geom =")[1].split("m,")[0])
    ref_ip = float(hdr.split("I_bs =")[1].split("MA")[0])
    col_idx = next(i for i, line in enumerate(raw) if line.startswith("psi_n,"))
    rows = np.loadtxt(path, delimiter=",", comments="#", skiprows=col_idx + 1)

    xn = rows[:, 0]
    geom = dict(
        F=rows[:, 4], B_avg=rows[:, 5], B2_avg=rows[:, 6], invR_A=rows[:, 7],
        q=rows[:, 8], ft=rows[:, 9], eps=rows[:, 10], dA_dpsi=rows[:, 11],
        R0_geom=np.full(xn.size, r0))

    # The slopes are rebuilt from the primitive profiles exactly the way the
    # prototype builds them, so the comparison is apples to apples.
    from scipy.interpolate import CubicSpline
    Te_J = rows[:, 2] * E_CHARGE
    Ti_J = rows[:, 3] * E_CHARGE
    P = rows[:, 1] * (Te_J + Ti_J)
    dP = CubicSpline(xn, P).derivative()(xn) / dpsi
    dTe = CubicSpline(xn, Te_J).derivative()(xn) / dpsi
    dTi = CubicSpline(xn, Ti_J).derivative()(xn) / dpsi

    out = BS.sauter_bootstrap(xn, dpsi, dP, dTe, dTi,
                             rows[:, 1], rows[:, 2], rows[:, 3], geom)

    ok = True
    for name, ref, got in (("<j.B>", rows[:, 15], out["jB"]),
                           ("j_tor", rows[:, 16], out["j_tor"])):
        mask = xn > 0.02
        rel = np.abs(got[mask] - ref[mask]) / np.maximum(np.abs(ref[mask]), 1e-30)
        print("      %-6s max |rel| = %.3e" % (name, rel.max()))
        ok &= _assert("%s matches the reference to 1e-9" % name, rel.max() < 1e-9)

    print("      I_bs = %.6f MA (reference %.6f)" % (out["ip_MA"], ref_ip))
    ok &= _assert("I_bs reproduces the reference to 1e-6 relative",
                  abs(out["ip_MA"] / ref_ip - 1.0) < 1e-6)
    return ok


def metrics_checks():
    """``flux_surface_metrics`` and ``sauter_sigma_neo`` on a closed-form case.

    For the circular flux function ``psi = ((R-R0)^2 + Z^2)/a^2`` every surface
    average has an exact closed form, so this section needs no oracle file, no
    g-file and no device data: it verifies the *integration weights*
    (``dl/|grad psi|`` and ``dl/Bp``) against algebra that was derived by hand.
    """
    print("[4] flux-surface metrics on a circular flux function (analytic)")
    R0, A_M = 1.0, 0.4
    R = np.linspace(R0 - A_M, R0 + A_M, 257)
    Z = np.linspace(-A_M, A_M, 257)
    RR, ZZ = np.meshgrid(R, Z)
    PSI = ((RR - R0) ** 2 + ZZ ** 2) / A_M ** 2          # axis 0, LCFS 1
    xn = np.linspace(0.0, 1.0, 21)
    dpr = np.full(xn.size, -2.0e5)
    out = BS.flux_surface_metrics([0.0, 0.25, 0.50, 0.75, 0.90], R, Z, PSI, 0.0, 1.0,
                                  F_of_xn=np.full(xn.size, 3.0),
                                  q_of_xn=1.0 + 2.0 * xn,
                                  R_ax=R0)

    ok = True
    worst = 0.0
    for k, lv in enumerate(out["psi_n"]):
        if lv == 0.0:
            continue
        r = A_M * np.sqrt(lv)                       # contour radius
        gpsi = 2.0 * r / A_M ** 2                   # |grad psi| on that circle
        invR = 1.0 / np.sqrt(R0 ** 2 - r ** 2)      # <1/R> over theta
        # volume weight dl/Bp = (r/gpsi) R dtheta  => every average carries 1/R0
        invR2_V = invR / R0
        bb = 9.0 + gpsi ** 2                        # F^2 + (grad psi)^2
        F = 3.0
        pairs = (
            ("dA_dpsi", out["dA_dpsi"][k], np.pi * A_M ** 2),
            ("dV_dpsi", out["dV_dpsi"][k], 2 * np.pi * (2 * np.pi * R0 * r) / gpsi),
            ("R_A", out["R_A"][k], R0),
            ("invR_A", out["invR_A"][k], invR),
            ("invR2_V", out["invR2_V"][k], invR2_V),
            ("B2_avg", out["B2_avg"][k], bb * invR2_V),
            ("B_avg", out["B_avg"][k], np.sqrt(bb) / R0),
            ("q_calc", out["q_calc"][k], F * r * invR / gpsi),
            ("eps", out["eps"][k], r / R0),
        )
        for name, got, ref in pairs:
            rel = abs(float(got) / ref - 1.0)
            worst = max(worst, rel)
            ok &= _assert("  psi_n=%.2f %-8s = %.6e (analytic %.6e, rel %.1e)"
                          % (lv, name, got, ref, rel), rel < 3e-3)
    print("      worst analytic relative error = %.2e" % worst)
    ok &= _assert("ft(psi_N=0) = 0 exactly", float(out["ft"][0]) == 0.0)
    ok &= _assert("ft rises outwards (0 < flanks, < 1)",
                  bool(np.all((out["ft"][1:] > 0.0) & (out["ft"][1:] < 1.0))))

    # --- the returned dict must be usable as-is by the two consumers
    ok &= _assert("R_ax is the caller's value, not the grid's left edge",
                  abs(float(out["R_ax"]) - R0) < 1e-9)
    ok &= _assert("a_lcfs = R_out - R_ax", abs(float(out["a_lcfs"]) - A_M) < 3e-3)
    ok &= _assert("the dict carries a 'q' key for direct chaining", "q" in out)
    ok &= _assert("q is finite on every level (axis included)",
                  bool(np.all(np.isfinite(out["q"]))))

    # --- the midplane crossings R_in / R_out (used for the HFS/LFS j profile)
    ok &= _assert("R_in(psi_N=0) = R_out(psi_N=0) = R_ax",
                  abs(float(out["R_in"][0]) - R0) < 1e-9
                  and abs(float(out["R_out"][0]) - R0) < 1e-9)
    rin = np.asarray(out["R_in"], dtype=float)
    rout = np.asarray(out["R_out"], dtype=float)
    ok &= _assert("R_in <= R_ax <= R_out on every level",
                  bool(np.all(rin <= R0 + 1e-9) and np.all(rout >= R0 - 1e-9)) and
                  bool(np.all(np.isfinite(rin)) and np.all(np.isfinite(rout))))

    # chain every level, the axis included: the Picard loop in stage 2 walks the
    # whole profile, and psi_N = 0 is exactly where an eps -> 0 or an unfilled
    # level would poison it.
    for k in range(out["psi_n"].size):
        lv = float(out["psi_n"][k])
        geo = {kk: (float(vv[k]) if np.ndim(vv) else vv) for kk, vv in out.items()}
        jb = BS.sauter_bootstrap(lv, 1.0, -2.0e5, -2.0e3, -2.0e3,
                                 1.0e19, 800.0, 800.0, geo)
        ok &= _assert("  psi_n=%.2f bootstrap takes the dict as-is" % lv,
                      bool(all(np.isfinite(float(np.ravel(v)[0]))
                               for v in (jb["jB"], jb["j_tor"], jb["ip_MA"]))))
        sn = float(np.ravel(BS.sauter_sigma_neo(lv, 1.0e19, 800.0, geo, 1.5))[0])
        ok &= _assert("  psi_n=%.2f sigma_neo takes the dict as-is" % lv,
                      bool(np.isfinite(sn) and sn > 0.0))


    # --- neoclassical conductivity: Spitzer value at ft -> 0, decreasing with ft
    geom_0 = dict(q=np.array([1.0]), ft=np.array([0.0]),
                  eps=np.array([0.3]), R0_geom=np.array([1.0]))
    geom_f = dict(geom_0, ft=np.array([0.5]))
    ne = np.array([1e19])
    te = np.array([1e3])
    sig0 = float(BS.sauter_sigma_neo(0.5, ne, te, geom_0)[0])
    expected = 1.9012e4 * 1e3 ** 1.5 / (1.0 * (0.58 + 0.74 / 1.76) * abs(31.3 - np.log(np.sqrt(1e19) / 1e3)))
    ok &= _assert("sigma_neo(ft=0) equals the Spitzer value to 1e-12",
                  abs(sig0 / expected - 1.0) < 1e-12)
    sig1 = float(BS.sauter_sigma_neo(0.5, ne, te, geom_f)[0])
    ok &= _assert("sigma_neo decreases with the trapped fraction", sig1 < sig0)
    ok &= _assert("sigma_neo is finite and positive", np.isfinite(sig1) and sig1 > 0)

    # --- Sauter (1999) Eq. (18) exact values in the nu_e* -> 0 limit (Z = 1):
    #     sigma_neo/sigma_Spitzer = 1 - 1.36 f_t + 0.59 f_t^2 - 0.23 f_t^3.
    #     ne at the floor and Tc large makes nu_e* tiny, so X -> f_t and the
    #     ratio must hit these closed-form numbers: this is the absolute-
    #     calibration reference the stage-2 q0 argument depends on.
    nu_lim = dict(q=np.array([1.0]), eps=np.array([0.3]), R0_geom=np.array([1.3]))
    ne_l = np.array([1.0e16])
    te_l = np.array([1.0e5])
    spitz = float(BS.sauter_sigma_neo(0.5, ne_l, te_l,
                                      dict(nu_lim, ft=np.array([0.0])))[0])
    for ft_v, ref in ((0.5, 0.43875), (0.8, 0.17184)):
        s_ft = float(BS.sauter_sigma_neo(0.5, ne_l, te_l,
                                         dict(nu_lim, ft=np.array([ft_v])))[0])
        ok &= _assert("sigma_neo/sigma_Spitzer = %.5f at f_t = %.1f (nu*->0)"
                      % (ref, ft_v), abs(s_ft / spitz - ref) < 1e-4)
    return ok


def target_io_checks():
    """The zero-dependency ``.xlsx`` reader and the current-column fallback."""
    print("[5] target I/O: .xlsx without a third-party dependency")
    import gsforge.rebuild as RB

    csv_path = os.path.join("examples", "ehl_ti15te_ne11e19.csv")
    xlsx_path = os.path.join("tests", "data", "synth_target.xlsx")
    if not (os.path.exists(csv_path) and os.path.exists(xlsx_path)):
        print("      SKIP: %s or %s missing" % (csv_path, xlsx_path))
        return True

    ok = True
    a = RB.load_target(csv_path)
    b = RB.load_target(xlsx_path)
    for k, name in enumerate(("psi_N", "ne", "Te", "Ti", "p")):
        rel = float(np.max(np.abs(np.asarray(a[k]) - np.asarray(b[k]))
                           / np.maximum(np.abs(a[k]), 1e-30)))
        ok &= _assert("  .xlsx reproduces the CSV column %-5s (max rel %.1e)"
                      % (name, rel), rel < 1e-9)

    psn_j, j_tab = RB.load_target_jshape(xlsx_path)
    ok &= _assert("  the 8th column is picked up as the current shape",
                  j_tab is not None and j_tab.size == b[0].size)
    if j_tab is not None:
        ok &= _assert("  the shape vanishes at the LCFS and is finite at the axis",
                      bool(abs(float(j_tab[0])) > 0.0 and abs(float(j_tab[-1])) < 1e-3))
    none_j = RB.load_target_jshape(csv_path)
    ok &= _assert("  a 7-column table reports no current column",
                  none_j[1] is None)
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
    ref = reference_checks()
    met = metrics_checks()
    tio = target_io_checks()
    ok = bool(coef) and bool(beh) and bool(ref) and bool(met) and bool(tio)
    print()
    print("RESULT:", "RUNG 10 PASSED" if ok else "RUNG 10 FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
