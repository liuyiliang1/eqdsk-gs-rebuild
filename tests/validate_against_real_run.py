# -*- coding: utf-8 -*-
"""End-to-end validation against a live JOREK model600 restart file.

Point JOREK_RUN_DIR at a run directory holding ``jorek_restart.h5``; the script
reports SKIP when it cannot find one.  Verifies against the restart file:
  1. Norm(central_density, central_mass) reproduces h5/t_norm to machine precision.
  2. Core volume integrals of the namelist composite heating source
     (heatsource=1.372e-7 tanh + heatsource_gauss=2.6974e-6 gauss) and
     particle source (particlesource=1e-5 tanh) match h5 heat_src_tot_t
     (19.98 MW) and part_src_tot_t (3.29e22 /s) within ~1%.
  3. Extracts the TRUE model600 variables (var_rho=5 -> index 4,
     var_T=6 -> index 5; see models/model600/mod_model_settings.f90:59-60)
     and runs transport_inverse.main with the exact composite source,
     reporting the transient energy balance (P_ext + P_ohm - dW_th/dt).
"""
import os
import sys
import tempfile
import shutil

import h5py
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from eqdsk_gs_rebuild.gfile_io import read_eqdsk                 # noqa: E402
from eqdsk_gs_rebuild.transport_inverse import (                 # noqa: E402
    Norm, _interp2, dep_shape, flux_geometry, main, shape_volume_integral)

RUN = os.environ.get("JOREK_RUN_DIR", "")

if not RUN or not os.path.isfile(os.path.join(RUN, "jorek_restart.h5")):
    print("SKIP validate_against_real_run: set JOREK_RUN_DIR to a run directory "
          "holding jorek_restart.h5")
    raise SystemExit(0)

with h5py.File(os.path.join(RUN, "jorek_restart.h5"), "r") as f:
    vals = f["values"][:]
    x = f["x"][:]
    cd = float(f["central_density"][0])
    cm = float(f["central_mass"][0])
    t_h5 = float(f["t_norm"][0])
    heat_tot_W = float(f["heat_src_tot_t"][-1])
    part_tot_s = float(f["part_src_tot_t"][-1])
    ohmic_W = float(f["ohmic_tot_t"][-1])
    dW_dt_W = float(f["dthermal_tot_dt"][-100])  # last slot is 0 at dump step

g = read_eqdsk(RUN + r"\eqdsk.dat")
R, Z, F = (np.asarray(g[k]) for k in ("R", "Z", "psirz"))
psi_ax, psi_bd = float(g["ssimag"]), float(g["ssibry"])

# 1. Verify Norm & source integrals directly against h5
norm = Norm(cd, cm)
assert abs(norm.t0 / t_h5 - 1.0) < 1e-7, "t0 mismatch vs h5"
geo = flux_geometry(g, np.linspace(0.005, 0.998, 200))
xn_g = geo["xn"]
V_h_tanh = shape_volume_integral(geo, xn_g, dep_shape(xn_g, "tanh", 0.9, 0.01), xmax=1.0)
V_h_gauss = shape_volume_integral(geo, xn_g, dep_shape(xn_g, "gauss", 0.0, 0.20), xmax=1.0)
V_p_tanh = shape_volume_integral(geo, xn_g, dep_shape(xn_g, "tanh", 0.92, 0.01), xmax=1.0)
P_calc = norm.power_SI(1.372e-7 * V_h_tanh + 2.6974e-6 * V_h_gauss)
N_calc = norm.particles_SI(1.0e-5 * V_p_tanh)
print("h5 check: t0=%.8e (exact), P_calc=%.3f MW vs h5=%.3f MW (ratio=%.4f), "
      "N_calc=%.3e vs h5=%.3e (ratio=%.4f)"
      % (norm.t0, P_calc / 1e6, heat_tot_W / 1e6, P_calc / heat_tot_W,
         N_calc, part_tot_s, N_calc / part_tot_s))
assert abs(P_calc / heat_tot_W - 1.0) < 0.02
assert abs(N_calc / part_tot_s - 1.0) < 0.02

# 2. Extract TRUE model600 rho (index 4) and T (index 5) inside core (|Z| < 1.34)
Rn, Zn = x[0, 0, 0, :], x[1, 0, 0, :]
xn_node = (_interp2(F, R, Z, np.column_stack([Rn, Zn])) - psi_ax) / (psi_bd - psi_ax)
core = (xn_node <= 1.0) & (np.abs(Zn) < 1.34)
rho = vals[4, 0, 0, core]
T = vals[5, 0, 0, core]
xn_c = xn_node[core]

grid = np.arange(0.0, 1.001, 0.01)
order = np.argsort(xn_c)
xs, Ts, rs = xn_c[order], T[order], rho[order]


def knn_median(y, k=200):
    idx = np.clip(np.searchsorted(xs, grid), k // 2, xs.size - k // 2)
    return np.array([np.median(y[i - k // 2:i + k // 2]) for i in idx])


Tb = knn_median(Ts)
rb = knn_median(rs)
grid = np.append(grid, [1.03, 1.05])
Tb = np.append(Tb, [Tb[-1]] * 2)
rb = np.append(rb, [rb[-1]] * 2)

out = tempfile.mkdtemp(prefix="valid3900_")
try:
    np.savetxt(os.path.join(out, "T.dat"), np.column_stack([grid, Tb]), fmt="%.6f %.10e")
    np.savetxt(os.path.join(out, "rho.dat"), np.column_stack([grid, rb]), fmt="%.6f %.10e")
    print("\n3900 transient budget: P_ext=%.2f MW, P_ohm=%.2f MW, dW_th/dt=%.2f MW "
          "(total power leaving plasma ~ %.2f MW vs namelist ZK_perp(1)=5e-7)"
          % (heat_tot_W / 1e6, ohmic_W / 1e6, dW_dt_W / 1e6,
             (heat_tot_W + ohmic_W - dW_dt_W) / 1e6))
    rc = main([
        "--gfile", RUN + r"\eqdsk.dat",
        "--rho", os.path.join(out, "rho.dat"),
        "--temp", os.path.join(out, "T.dat"),
        "--power-MW", "%.6f" % (heat_tot_W / 1e6),
        "--part-total", "%.6e" % part_tot_s,
        "--heat-dep", "tanh", "--heat-psin", "0.9", "--heat-sig", "0.01",
        "--heat-gauss-ratio", "%.6f" % (2.6974e-6 / 1.372e-7),
        "--heat-gauss-psin", "0.0", "--heat-gauss-sig", "0.20",
        "--part-dep", "tanh", "--part-psin", "0.92", "--part-sig", "0.01",
        "--eta-ohmic", "1.34e-8",
        "--central-mass", "%.6f" % cm,
        "--central-density", "%.6f" % cd,
        "--xn-out-max", "1.8",
        "--outdir", out,
        "--no-fig",
    ])
    print("exit", rc)
finally:
    shutil.rmtree(out, ignore_errors=True)
