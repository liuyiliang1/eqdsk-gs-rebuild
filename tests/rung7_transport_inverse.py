# -*- coding: utf-8 -*-
"""Physics, normalization, round-trip, and format tests for transport_inverse."""
import os
import shutil
import sys
import tempfile

import numpy as np
from scipy.integrate import cumulative_trapezoid

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from eqdsk_gs_rebuild import const                            # noqa: E402
from eqdsk_gs_rebuild.gfile_io import read_eqdsk               # noqa: E402
from eqdsk_gs_rebuild.transport_inverse import (               # noqa: E402
    Norm, build_output, composite_dep_shape, cumulative, dep_shape,
    flux_geometry, invert, read_profile, shape_volume_integral)

REF_DEFAULT = os.environ.get("EQDSK_REF", "")
G = sys.argv[1] if (len(sys.argv) > 1 and os.path.isfile(sys.argv[1])) else REF_DEFAULT
if not G or not os.path.isfile(G):
    print("SKIP rung7: no reference g-file; set EQDSK_REF or pass one as argv[1]")
    sys.exit(77)


class A(object):
    xn_start = 0.02
    xn_geo_max = 0.995
    n_geo = 201
    heat_dep = "tanh"
    heat_psin = 0.9
    heat_sig = 0.1
    heat_gauss_frac = 0.0
    heat_gauss_psin = 0.0
    heat_gauss_sig = 0.2
    heat_gauss_ratio = None
    part_dep = "tanh"
    part_psin = 0.9
    part_sig = 0.1
    part_gauss_frac = 0.0
    part_gauss_psin = 0.0
    part_gauss_sig = 0.2
    part_gauss_ratio = None
    eta_ohmic = 0.0
    eta_t_dep = True
    eta_t_min = 1e-4
    zk_times_density = False
    zk_density_floor = 1e-4
    dep_xmax = 1.0
    part_total = 1.0e23
    power_MW = 20.0
    n_out = 201
    xn_out_max = 1.8
    mask_frac = 0.02
    xn_valid_max = 0.92
    smooth = True
    smooth_lam = 0.0
    no_fig = True
    outdir = ""
    gfile = G
    rho = "synthetic"
    temp = "synthetic"


def _synth_profiles(g):
    """Build smooth positive JOREK-format (xn, rho, T) spanning [0, 1.4]."""
    xn = np.concatenate([np.linspace(0.0, 1.0, 129),
                         np.linspace(1.0 + 0.4 / 64, 1.4, 64)])
    p_eq = np.asarray(g["p"], dtype=float)
    xn_eq = np.linspace(0.0, 1.0, p_eq.size)
    p_on = np.interp(np.minimum(xn, 1.0), xn_eq, np.maximum(p_eq, 100.0))
    rho = 0.15 + 0.85 * (1.0 - np.minimum(xn, 1.0) ** 1.5) ** 0.8
    T = np.maximum(p_on * const.MU0 / rho, 1e-4)
    return xn, rho, T


def test_jorek_wiki_norm():
    """Pin Norm directly against JOREK Wiki normalization.pdf & h5 t_norm."""
    # EHL 3900: central_density=0.96067, central_mass=1.0 -> h5 t_norm=4.47730409e-7 s
    norm = Norm(0.96067, 1.0)
    t_h5 = 4.47730409e-7
    rel_t = abs(norm.t0 / t_h5 - 1.0)
    assert rel_t < 1e-7, "t0 mismatch vs JOREK h5: %.3e" % rel_t

    # Independent JOREK Wiki formula: S_T,SI = S_T / ((gamma - 1) * mu0 * t0)
    # => P_code = (gamma - 1) * P_W * mu0 * t0   (NOT divided by gamma - 1!)
    P_W = 20.0e6
    gamma = 5.0 / 3.0
    expected_P_code = (gamma - 1.0) * P_W * const.MU0 * norm.t0
    got_P_code = norm.power_code(P_W)
    assert abs(got_P_code / expected_P_code - 1.0) < 1e-14, \
        "power_code wrong: got %.6e expected %.6e" % (got_P_code, expected_P_code)
    assert abs(norm.power_SI(got_P_code) / P_W - 1.0) < 1e-14

    # Particle source: S_n,SI = S_rho * n0 / t0 => N_code = Ndot * t0 / n0
    N_s = 3.3e22
    expected_N_code = N_s * norm.t0 / (0.96067e20)
    assert abs(norm.particles_code(N_s) / expected_N_code - 1.0) < 1e-14

    # Diffusivity SI: D_SI = D / t0; chi_SI = ZK / ((gamma - 1) * rho * t0)
    assert abs(norm.D_to_SI(1e-6) / (1e-6 / norm.t0) - 1.0) < 1e-14
    chi_expected = 5e-7 / ((gamma - 1.0) * 0.5 * norm.t0)
    assert abs(norm.ZK_to_chi_SI(5e-7, 0.5, times_density=False) / chi_expected - 1.0) < 1e-14
    chi_td = 5e-7 / ((gamma - 1.0) * norm.t0)
    assert abs(norm.ZK_to_chi_SI(5e-7, 0.5, times_density=True) / chi_td - 1.0) < 1e-14
    print("norm check: t0=%.8e s (err %.1e)  P_code(20MW)=%.5e  OK"
          % (norm.t0, rel_t, got_P_code))


def test_cumulative_core(g, geo):
    """Core deposition normalization must NOT leak into clamped SOL [1, 1.4]."""
    xn, _, _ = _synth_profiles(g)
    flat = dep_shape(xn, "flat")
    frac, _ = cumulative(geo, xn, flat, xmax=1.0)
    assert abs(frac[0]) < 1e-14, "Q(0) != 0: %r" % frac[0]
    assert abs(np.interp(1.0, xn, frac) - 1.0) < 1e-12, "Q(1) != 1"
    # For flat deposition, Q(0.5) must match V(0.5)/V(1.0) closely (old bug gave ~0.17!)
    v_ratio = float(np.interp(0.5, geo["xn"], geo["V"]) / geo["V"][-1])
    q_half = float(np.interp(0.5, xn, frac))
    assert abs(q_half - v_ratio) < 0.03, \
        "flat Q(0.5)=%.4f vs V(0.5)/V(1)=%.4f (SOL leakage!)" % (q_half, v_ratio)
    print("cumulative check: flat Q(0.5)=%.4f vs V_ratio=%.4f  Q(1.0)=%.4f  OK"
          % (q_half, v_ratio, float(np.interp(1.0, xn, frac))))


def test_roundtrip_independent(g, geo):
    """Forward-solve from independent JOREK Wiki SI balance, then invert back."""
    args = A()
    norm = Norm(0.96067, 1.0)
    xn, rho_syn, _ = _synth_profiles(g)
    xg = geo["xn"]
    abs_dpsi = geo["abs_dpsi"]
    gamma = 5.0 / 3.0

    # Independent SI power deposited inside each surface: P_dep(psi) = Qfrac * P_W
    frac_T, _ = cumulative(geo, xn, dep_shape(xn, "tanh", 0.9, 0.1), xmax=1.0)
    Qg = np.interp(xg, xn, frac_T)
    P_W = args.power_MW * 1e6
    # From mod_integrals3D.f90:2086 & JOREK Wiki:
    #   P_cond_SI = (1 / ((gamma - 1) * MU0 * t0)) * ZK_TRUE * |dT/dpsi| * V' * <|grad psi|^2>
    # => |dT/dpsi| = (gamma - 1) * MU0 * t0 * P_dep_SI / (ZK_TRUE * V' * <|grad psi|^2>)
    ZK_TRUE = 3.0e-6
    dT_dpsi_mag = ((gamma - 1.0) * const.MU0 * norm.t0 * (Qg * P_W)
                   / (geo["Vp"] * geo["ang2"] * ZK_TRUE))
    T_g = 0.02 + cumulative_trapezoid(dT_dpsi_mag[::-1] * abs_dpsi,
                                      -xg[::-1], initial=0.0)[::-1]
    T_prof = np.interp(xn, xg, T_g, left=T_g[0], right=T_g[-1])

    # Independent particle balance: Ndot_SI = (n0 / t0) * D_TRUE * |drho/dpsi| * V' * <|grad psi|^2>
    D_TRUE = 1.0e-5
    N_s = args.part_total
    drho_dpsi_mag = ((norm.t0 / norm.n0) * (Qg * N_s)
                     / (geo["Vp"] * geo["ang2"] * D_TRUE))
    rho_g = 0.15 + cumulative_trapezoid(drho_dpsi_mag[::-1] * abs_dpsi,
                                        -xg[::-1], initial=0.0)[::-1]
    rho_prof = np.interp(xn, xg, rho_g, left=rho_g[0], right=rho_g[-1])

    tab = invert(g, xn, rho_prof, T_prof, P_W, norm, args, geo=geo)
    sel = (tab["xg"] > 0.15) & (tab["xg"] < 0.90)
    rel_zk = np.abs(tab["ZK"][sel] / ZK_TRUE - 1.0).max()
    rel_d = np.abs(tab["D"][sel] / D_TRUE - 1.0).max()
    print("roundtrip independent SI: ZK max err=%.2e  D max err=%.2e"
          % (rel_zk, rel_d))
    assert rel_zk < 0.03, "ZK not recovered: %.2e" % rel_zk
    assert rel_d < 0.03, "D not recovered: %.2e" % rel_d

    # Check zk_times_density = True gives ZK_TRUE / rho
    args_td = A()
    args_td.zk_times_density = True
    args_td.smooth = False
    tab_td = invert(g, xn, rho_prof, T_prof, P_W, norm, args_td, geo=geo)
    rel_td = np.abs(tab_td["ZK"][sel] * tab_td["rho_g"][sel] / ZK_TRUE - 1.0).max()
    assert rel_td < 0.03, "zk_times_density scaling err=%.2e" % rel_td

    # Check Ohmic heating option strictly increases P_tot_MW and ZK
    args_ohm = A()
    args_ohm.eta_ohmic = 1.34e-8
    args_ohm.smooth = False
    tab_ohm = invert(g, xn, rho_prof, T_prof, P_W, norm, args_ohm, geo=geo)
    assert tab_ohm["P_ohm_MW"] > 0.5, "expected noticeable Ohmic heating, got %.3f MW" % tab_ohm["P_ohm_MW"]
    assert np.all(tab_ohm["ZK"][sel] > tab["ZK_raw"][sel]), "Ohmic heating should raise steady ZK"
    print("ohmic check: P_ext=%.2f MW  P_ohm=%.2f MW  P_tot=%.2f MW  OK"
          % (tab_ohm["P_ext_MW"], tab_ohm["P_ohm_MW"], tab_ohm["P_tot_MW"]))


def test_files(g, geo):
    """Written files must survive JOREK's check_num_prof rules with LF endings."""
    outdir = tempfile.mkdtemp(prefix="rung7_")
    try:
        args = A()
        args.outdir = outdir
        norm = Norm(0.96067, 1.0)
        xn, rho, T = _synth_profiles(g)
        tab = invert(g, xn, rho, T, args.power_MW * 1e6, norm, args, geo=geo)
        xn_out, zk, dd, summary = build_output(tab, args, norm)
        for name in ("zkperp.dat", "dperp.dat"):
            path = os.path.join(outdir, name)
            raw_bytes = open(path, "rb").read()
            assert b"\r" not in raw_bytes, "%s contains CR (CRLF)" % name
            lines = [ln.split() for ln in raw_bytes.decode("ascii").splitlines() if ln.strip()]
            assert all(len(r) == 2 for r in lines), "not two columns"
            assert not any(r[0].startswith("#") for r in lines), "comment in profile file"
            x = np.array([float(r[0]) for r in lines])
            v = np.array([float(r[1]) for r in lines])
            assert abs(x[0]) <= 1e-6, "x(1)=%r" % x[0]
            assert x[-1] >= 1.03, "x(len)=%r" % x[-1]
            assert np.all(np.diff(x) > 0), "x not increasing"
            assert np.all(np.isfinite(v)) and np.all(v > 0), "bad values"
            print("%-10s %d pts  psi_N %.3f..%.3f  min %.3e  max %.3e"
                  % (name, x.size, x[0], x[-1], v.min(), v.max()))
        print("summary:", summary["ZK_perp"], summary["D_perp"])
    finally:
        shutil.rmtree(outdir, ignore_errors=True)


if __name__ == "__main__":
    if not os.path.isfile(G):
        print("SKIP: missing reference g-file %s" % G)
        sys.exit(77)
    test_jorek_wiki_norm()
    g_eq = read_eqdsk(G)
    geo_shared = flux_geometry(g_eq, np.linspace(0.02, 0.995, 101))
    test_cumulative_core(g_eq, geo_shared)
    test_roundtrip_independent(g_eq, geo_shared)
    test_files(g_eq, geo_shared)
    print("RUNG 7 PASSED")
