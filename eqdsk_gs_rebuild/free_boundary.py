# -*- coding: utf-8 -*-
"""free_boundary.py - Global P2 delta-psi Grad-Shafranov continuation with virtual PF coils.

WHY THIS MODULE EXISTS
    A fixed-boundary GS solve on the LCFS domain + an affine rescaling of the
    reference field outside the LCFS leaves a surface current sheet on the LCFS
    (whenever Ip_new/Ip_ref != dpsi_new/dpsi_ref or the current multipoles
    change, e.g. from a steeper H-mode pedestal).  When JOREK subsequently
    re-solves Grad-Shafranov inside the first wall using the g-file's wall flux
    as its Dirichlet boundary condition, that surface current vanishes and the
    X-points drift (tens to hundreds of mm).

HOW IT SOLVES IT
    Decompose the global field on the ENTIRE EQDSK box as

        psi_new(R, Z) = psi_ref(R, Z) + delta_psi(R, Z) .

    Because all original PF coils (even those located inside the EQDSK box
    outside the first wall) are identical in psi_ref and psi_new, their
    currents cancel identically in the difference PDE:

        Delta*(delta_psi) = mu0 R (j_new(psi_new) - j_ref(psi_ref))   in box

    with j = 0 outside the core plasma.  We solve this nonlinear PDE on the
    entire EQDSK box with P2 quadratic finite elements (ElementTriP2), driven
    by a ring of virtual PF adjustment coils placed strictly OUTSIDE the box
    (so delta_psi_PF is C^inf vacuum everywhere inside the box).  Linear
    least-squares feedback on the virtual coil currents pins:
      1. grad(psi_new) = 0 at the reference X-point(s),
      2. psi_new = psi_bnd along the reference LCFS and divertor legs
         (weighted by 1/|grad psi_ref| = geometric normal displacement in m).

    When the reference is up-down symmetric (e.g. symmetric double-null), the
    solve runs on the upper half-box Z >= 0 with natural Neumann BC dpsi/dZ = 0
    on Z = 0 and symmetric coil pairs, guaranteeing machine-precision up-down
    symmetry (max|psi(Z) - psi(-Z)| = 0).

    Because psi_new satisfies the exact GS PDE across the LCFS, SOL, and wall
    boundary with ZERO stitching discontinuities, feeding the resulting g-file
    and JOREK profile files into JOREK's wall-boundary GS solver reproduces the
    X-points to sub-millimeter precision (< 0.5 mm on EHL 3900).
"""
from __future__ import print_function

import re
import numpy as np
from scipy.interpolate import CubicSpline, RectBivariateSpline
from scipy.optimize import root
from scipy.special import ellipe, ellipk
import scipy.sparse.linalg as spla
from skfem import Basis, BilinearForm, ElementTriP2, LinearForm, asm

from . import gs_fem as F
from .const import MU0


# ---------------------------------------------------------------------------
# Toroidal Grad-Shafranov Green's function
# ---------------------------------------------------------------------------
def green_gs(R, Z, Rc, Zc, eps=1e-12):
    """Axisymmetric Grad-Shafranov Green's function G(R, Z; Rc, Zc).

    Sign convention:
        Delta*(-G) = +mu0 * R * delta(R - Rc) * delta(Z - Zc),
    so for positive toroidal current I_c > 0 in the standard JOREK/EFIT
    convention (psi_ax < psi_bnd, Delta* psi = +mu0 R j_phi > 0), the flux
    contribution is psi = -I_c * G.
    """
    R = np.asarray(R, dtype=float)
    Z = np.asarray(Z, dtype=float)
    Rc = np.asarray(Rc, dtype=float)
    Zc = np.asarray(Zc, dtype=float)
    den = (R + Rc) ** 2 + (Z - Zc) ** 2 + eps
    k2 = np.clip(4.0 * R * Rc / den, 1e-15, 1.0 - 1e-12)
    k = np.sqrt(k2)
    return ((MU0 / (2.0 * np.pi)) * np.sqrt(R * Rc)
            * ((2.0 - k2) * ellipk(k2) - 2.0 * ellipe(k2)) / k)


def green_grad(R, Z, Rc, Zc, h=1e-5):
    """(dG/dR, dG/dZ) by central finite difference."""
    dR = (green_gs(R + h, Z, Rc, Zc) - green_gs(R - h, Z, Rc, Zc)) / (2.0 * h)
    dZ = (green_gs(R, Z + h, Rc, Zc) - green_gs(R, Z - h, Rc, Zc)) / (2.0 * h)
    return dR, dZ


# ---------------------------------------------------------------------------
# Geometry and critical-point helpers
# ---------------------------------------------------------------------------
def is_updown_symmetric(Z, psi, dpsi, tol=1e-5):
    """True when Z is symmetric about 0 and psi(Z) == psi(-Z) within tol*|dpsi|."""
    Z = np.asarray(Z, dtype=float)
    if abs(Z[0] + Z[-1]) > 1e-5 * max(abs(Z[-1] - Z[0]), 1.0):
        return False
    if np.max(np.abs(Z + Z[::-1])) > 1e-5 * max(abs(Z[-1] - Z[0]), 1.0):
        return False
    asym = float(np.max(np.abs(psi - psi[::-1, :]))) / max(abs(float(dpsi)), 1e-30)
    return asym < tol


def _find_stationary(spl, r0, z0, bounds=None):
    """Newton root of grad(psi) = 0 on a RectBivariateSpline(Z, R, psi)."""
    sol = root(
        lambda x: [float(spl(x[1], x[0], dx=0, dy=1)[0, 0]),
                   float(spl(x[1], x[0], dx=1, dy=0)[0, 0])],
        [float(r0), float(z0)],
        tol=1e-12,
    )
    if not sol.success or not np.isfinite(sol.x).all():
        return None
    r, z = float(sol.x[0]), float(sol.x[1])
    if bounds is not None:
        rmin, rmax, zmin, zmax = bounds
        if not (rmin <= r <= rmax and zmin <= z <= zmax):
            return None
    return (r, z)


def _hessian_det(spl, r, z):
    prr = float(spl(z, r, dx=0, dy=2)[0, 0])
    pzz = float(spl(z, r, dx=2, dy=0)[0, 0])
    prz = float(spl(z, r, dx=1, dy=1)[0, 0])
    return prr * pzz - prz * prz


def detect_xpoints(R, Z, psi, psi_ax, psi_bnd, rmaxis=None, zmaxis=None,
                   search_band=0.06):
    """Locate magnetic axis and lower/upper X-point saddles via bicubic spline.

    Returns dict with keys:
      'axis':  (r, z)
      'lower': (r, z) or None
      'upper': (r, z) or None
    """
    R = np.asarray(R, dtype=float)
    Z = np.asarray(Z, dtype=float)
    psi = np.asarray(psi, dtype=float)
    dpsi = float(psi_bnd) - float(psi_ax)
    dR = float(R[1] - R[0])
    dZ = float(Z[1] - Z[0])
    spl = RectBivariateSpline(Z, R, psi, kx=3, ky=3)
    bounds = (float(R[1]), float(R[-2]), float(Z[1]), float(Z[-2]))

    # Magnetic axis
    if rmaxis is None or zmaxis is None:
        kax = np.unravel_index(
            np.argmin(psi) if dpsi > 0 else np.argmax(psi), psi.shape)
        r_seed, z_seed = float(R[kax[1]]), float(Z[kax[0]])
    else:
        r_seed, z_seed = float(rmaxis), float(zmaxis)
    ax = _find_stationary(spl, r_seed, z_seed, bounds=bounds) or (r_seed, z_seed)

    gpz, gpr = np.gradient(psi, dZ, dR)
    grad = np.hypot(gpr, gpz)
    band = np.abs(psi - psi_bnd) < search_band * abs(dpsi)
    # Exclude grid boundary cells and immediate axis neighbourhood
    interior = np.zeros_like(band)
    interior[2:-2, 2:-2] = True
    RR, ZZ = np.meshgrid(R, Z)
    far_from_ax = np.hypot(RR - ax[0], ZZ - ax[1]) > 0.15 * (R[-1] - R[0])

    out = {"axis": ax, "lower": None, "upper": None}
    for tag, half in (("lower", Z <= ax[1]), ("upper", Z > ax[1])):
        mask = band & interior & far_from_ax & half[:, None]
        if not mask.any():
            continue
        gmask = np.where(mask, grad, np.inf)
        # Try top 3 local minima of |grad psi| in this half-plane
        flat_order = np.argsort(gmask.ravel())[:12]
        best_pt = None
        best_err = np.inf
        for idx in flat_order:
            iz, ir = np.unravel_index(idx, gmask.shape)
            if not np.isfinite(gmask[iz, ir]):
                break
            pt = _find_stationary(spl, R[ir], Z[iz], bounds=bounds)
            if pt is None:
                continue
            r, z = pt
            if (tag == "lower" and z > ax[1]) or (tag == "upper" and z <= ax[1]):
                continue
            # Must be a saddle point (det(H) < 0) near psi = psi_bnd
            if _hessian_det(spl, r, z) >= 0.0:
                continue
            pv = float(spl(z, r)[0, 0])
            rel_err = abs(pv - psi_bnd) / max(abs(dpsi), 1e-30)
            if rel_err < 0.03 and rel_err < best_err:
                best_err = rel_err
                best_pt = pt
        out[tag] = best_pt
    return out


def load_wall_polygon(path):
    """Load a closed limiter/wall polygon (N, 2) from a JOREK namelist or 2-col text."""
    txt = open(path, "r", encoding="utf-8", errors="ignore").read()
    pts = []
    for line in txt.splitlines():
        s = line.split("!")[0].split("#")[0].strip()
        if not s:
            continue
        m = re.search(
            r"R_limiter\(\s*\d+\)\s*=\s*([0-9eEdD.+-]+)\s*,"
            r"\s*Z_limiter\(\s*\d+\)\s*=\s*([0-9eEdD.+-]+)", s)
        if m:
            pts.append((float(m.group(1).replace("d", "e").replace("D", "E")),
                        float(m.group(2).replace("d", "e").replace("D", "E"))))
    if not pts:
        arr = np.loadtxt(path, comments="#")
        if arr.ndim != 2 or arr.shape[1] < 2:
            raise ValueError("wall file %s: expected R_limiter/Z_limiter or 2 columns" % path)
        pts = [(float(r), float(z)) for r, z in arr[:, :2]]
    poly = np.asarray(pts, dtype=float)
    if len(poly) >= 2 and np.allclose(poly[0], poly[-1]):
        poly = poly[:-1]
    keep = [0]
    for i in range(1, len(poly)):
        if np.hypot(poly[i, 0] - poly[keep[-1], 0], poly[i, 1] - poly[keep[-1], 1]) > 1e-5:
            keep.append(i)
    return poly[keep]


def find_wall_strike_points(spl, level, wall_poly, z_x_lo=None, z_x_up=None, z_min=None):
    """Find intersections of psi(R, Z) == level with divertor segments of wall_poly.

    Only segments extending beyond the X-point vertical bounds (when provided)
    are searched so main-chamber grazing points are excluded.
    Returns sorted list of ``(R, Z)`` tuples.
    """
    if wall_poly is None or len(wall_poly) < 3:
        return []
    strikes = []
    n = len(wall_poly)
    for i in range(n):
        a = wall_poly[i]
        b = wall_poly[(i + 1) % n]
        if z_min is not None and a[1] < z_min - 1e-6 and b[1] < z_min - 1e-6:
            continue
        # Restrict to divertor regions beyond X-point Z when X-points exist
        if z_x_up is not None or z_x_lo is not None:
            in_div = False
            if z_x_up is not None and (a[1] > z_x_up - 0.05 or b[1] > z_x_up - 0.05):
                in_div = True
            if z_x_lo is not None and (a[1] < z_x_lo + 0.05 or b[1] < z_x_lo + 0.05):
                in_div = True
            if not in_div:
                continue
        pa = float(spl(a[1], a[0])[0, 0]) - level
        pb = float(spl(b[1], b[0])[0, 0]) - level
        if pa * pb <= 0.0 and pa != pb:
            t0_, t1_ = 0.0, 1.0
            fa = pa
            for _ in range(36):
                tm = 0.5 * (t0_ + t1_)
                rm = a[0] + tm * (b[0] - a[0])
                zm = a[1] + tm * (b[1] - a[1])
                fm = float(spl(zm, rm)[0, 0]) - level
                if fa * fm <= 0.0:
                    t1_ = tm
                else:
                    t0_ = tm
                    fa = fm
            tm = 0.5 * (t0_ + t1_)
            rs = float(a[0] + tm * (b[0] - a[0]))
            zs = float(a[1] + tm * (b[1] - a[1]))
            if z_min is not None and zs < z_min - 1e-6:
                continue
            # Deduplicate vertices hit by two adjacent segments
            if all(np.hypot(rs - rx, zs - zx) > 1e-4 for rx, zx in strikes):
                strikes.append((rs, zs))
    strikes.sort(key=lambda p: (round(p[1], 3), p[0]))
    return strikes


def _point_in_poly(poly, pr, pz):
    poly = np.asarray(poly, dtype=float)
    n = poly.shape[0]
    inside = np.zeros(pr.size, dtype=bool)
    for i in range(n):
        y1 = poly[i, 1]
        y2 = poly[(i + 1) % n, 1]
        if y1 == y2:
            continue
        cond = (y1 > pz) != (y2 > pz)
        xint = (poly[(i + 1) % n, 0] - poly[i, 0]) * (pz - y1) / (y2 - y1) + poly[i, 0]
        inside ^= cond & (pr < xint)
    return inside


def _extract_separatrix_controls(R, Z, psi, spl, level, wall_poly,
                                 z_min=None, z_x_lo=None, z_x_up=None,
                                 n_lcfs=45, n_legs=25):
    """Sample reference separatrix (LCFS + divertor legs inside wall) and refine
    every point onto the exact bicubic spline contour.

    Returns (ctrl_r, ctrl_z, grad_mag, is_leg).
    """
    pts = []
    nz, nr = psi.shape
    for j in range(nz):
        if z_min is not None and Z[j] < z_min - 1e-9:
            continue
        row = psi[j] - level
        idx = np.where((row[:-1] * row[1:]) <= 0.0)[0]
        for i in idx:
            d = row[i + 1] - row[i]
            if d == 0.0:
                continue
            t = -row[i] / d
            pts.append((R[i] + t * (R[i + 1] - R[i]), Z[j]))
    for j in range(nz - 1):
        if z_min is not None and Z[j + 1] < z_min - 1e-9:
            continue
        r0 = psi[j] - level
        r1 = psi[j + 1] - level
        idx = np.where((r0 * r1) <= 0.0)[0]
        for i in idx:
            d = r1[i] - r0[i]
            if d == 0.0:
                continue
            t = -r0[i] / d
            z_p = Z[j] + t * (Z[j + 1] - Z[j])
            if z_min is None or z_p >= z_min - 1e-9:
                pts.append((R[i], z_p))

    if not pts:
        return np.empty(0), np.empty(0), np.empty(0), np.empty(0, dtype=bool)

    pts = np.asarray(pts, dtype=float)
    if wall_poly is not None and len(wall_poly) >= 3:
        pts = pts[_point_in_poly(wall_poly, pts[:, 0], pts[:, 1])]

    # Snap every crossing onto the exact spline level set psi = level
    refined = []
    grads = []
    rmin, rmax = float(R[1]), float(R[-2])
    zmin_b = float(z_min) if z_min is not None else float(Z[1])
    zmax_b = float(Z[-2])
    for r, z in pts:
        for _ in range(4):
            f = float(spl(z, r)[0, 0]) - level
            gr = float(spl(z, r, dx=0, dy=1)[0, 0])
            gz = float(spl(z, r, dx=1, dy=0)[0, 0])
            g2 = gr * gr + gz * gz
            if g2 < 1e-8:
                break
            r = np.clip(r - f * gr / g2, rmin, rmax)
            z = np.clip(z - f * gz / g2, zmin_b, zmax_b)
        gr = float(spl(z, r, dx=0, dy=1)[0, 0])
        gz = float(spl(z, r, dx=1, dy=0)[0, 0])
        gmag = float(np.hypot(gr, gz))
        if gmag > 1e-4:
            refined.append((r, z))
            grads.append(gmag)

    refined = np.asarray(refined, dtype=float)
    grads = np.asarray(grads, dtype=float)
    if refined.size == 0:
        return np.empty(0), np.empty(0), np.empty(0), np.empty(0, dtype=bool)

    is_leg = np.zeros(len(refined), dtype=bool)
    if z_x_up is not None:
        is_leg |= refined[:, 1] > z_x_up + 0.02
    if z_x_lo is not None:
        is_leg |= refined[:, 1] < z_x_lo - 0.02

    lcfs_idx = np.where(~is_leg)[0]
    leg_idx = np.where(is_leg)[0]

    # Order LCFS points by angle around centroid so uniform subsampling covers the whole contour
    chosen = []
    if lcfs_idx.size > 0:
        rc = refined[lcfs_idx, 0].mean()
        zc = refined[lcfs_idx, 1].mean()
        ang = np.arctan2(refined[lcfs_idx, 1] - zc, refined[lcfs_idx, 0] - rc)
        lcfs_idx = lcfs_idx[np.argsort(ang)]
        k_take = min(n_lcfs, lcfs_idx.size)
        chosen.append(lcfs_idx[np.linspace(0, lcfs_idx.size - 1, k_take, dtype=int)])
    if leg_idx.size > 0:
        # Order leg points by Z then R so all divertor legs are sampled evenly
        order = np.lexsort((refined[leg_idx, 0], np.round(refined[leg_idx, 1], 2)))
        leg_idx = leg_idx[order]
        k_take = min(n_legs, leg_idx.size)
        chosen.append(leg_idx[np.linspace(0, leg_idx.size - 1, k_take, dtype=int)])

    idx_all = np.concatenate(chosen) if chosen else np.empty(0, dtype=int)
    return (refined[idx_all, 0], refined[idx_all, 1],
            grads[idx_all], is_leg[idx_all])


# ---------------------------------------------------------------------------
# P2 mesh builder + virtual PF coil ring
# ---------------------------------------------------------------------------
def _build_p2_box(r0, r1, z0, z1, lc, half_sym=False, quiet=True):
    poly = np.array([[r0, z0], [r1, z0], [r1, z1], [r0, z1]], dtype=float)
    mesh, bnd_facets = F.mesh_polygon(poly, lc, quiet=quiet)
    basis = Basis(mesh, ElementTriP2(), intorder=6)

    @BilinearForm
    def gs_stiff(u, v, w):
        return (u.grad[0] * v.grad[0] + u.grad[1] * v.grad[1]) / w.x[0]

    K = asm(gs_stiff, basis)
    if half_sym:
        f_mid_z = 0.5 * (mesh.p[1, mesh.facets[0, bnd_facets]]
                         + mesh.p[1, mesh.facets[1, bnd_facets]])
        dir_facets = bnd_facets[np.abs(f_mid_z - z0) > 1e-6]
        dirichlet = np.unique(basis.get_dofs(dir_facets).all())
    else:
        dirichlet = np.unique(basis.get_dofs(bnd_facets).all())
    free = np.setdiff1d(np.arange(basis.N), dirichlet)
    coords = basis.doflocs
    return mesh, basis, K, dirichlet, free, coords[0], coords[1]


def _build_p2_polygon(poly, lc, quiet=True):
    mesh, bnd_facets = F.mesh_polygon(poly, lc, quiet=quiet)
    basis = Basis(mesh, ElementTriP2(), intorder=6)

    @BilinearForm
    def gs_stiff(u, v, w):
        return (u.grad[0] * v.grad[0] + u.grad[1] * v.grad[1]) / w.x[0]

    K = asm(gs_stiff, basis)
    dirichlet = np.unique(basis.get_dofs(bnd_facets).all())
    free = np.setdiff1d(np.arange(basis.N), dirichlet)
    coords = basis.doflocs
    return mesh, basis, K, dirichlet, free, coords[0], coords[1]


def _make_virtual_coils(R, Z, symmetric=True):
    """Place axisymmetric virtual PF coils strictly outside the EQDSK box."""
    rmin, rmax = float(R[0]), float(R[-1])
    zmin, zmax = float(Z[0]), float(Z[-1])
    dr_box = rmax - rmin
    dz_box = zmax - zmin

    r_left = max(0.05 * rmin, rmin - 0.10 * dr_box)
    r_right = rmax + 0.10 * dr_box
    z_top = zmax + 0.035 * dz_box
    z_bot = zmin - 0.035 * dz_box

    coils = []
    if symmetric:
        for zc in np.linspace(0.0, zmax + 0.02 * dz_box, 9):
            coils.append((r_left, float(zc), zc > 0.0))
        for rc in np.linspace(rmin + 0.02 * dr_box, r_right, 8):
            coils.append((float(rc), z_top, True))
        for zc in np.linspace(0.0, zmax - 0.03 * dz_box, 7):
            coils.append((r_right, float(zc), zc > 0.0))
    else:
        for zc in np.linspace(z_bot, z_top, 14):
            coils.append((r_left, float(zc), False))
        for rc in np.linspace(rmin + 0.05 * dr_box, rmax - 0.05 * dr_box, 8):
            coils.append((float(rc), z_top, False))
            coils.append((float(rc), z_bot, False))
        for zc in np.linspace(z_bot, z_top, 14):
            coils.append((r_right, float(zc), False))
    return coils


def _eval_coil_basis(coils, Rq, Zq):
    Rq = np.asarray(Rq, dtype=float).ravel()
    Zq = np.asarray(Zq, dtype=float).ravel()
    nc = len(coils)
    M = np.empty((Rq.size, nc + 1), dtype=float)
    for k, (rc, zc, paired) in enumerate(coils):
        if paired:
            M[:, k] = -(green_gs(Rq, Zq, rc, +zc) + green_gs(Rq, Zq, rc, -zc))
        else:
            M[:, k] = -green_gs(Rq, Zq, rc, zc)
    M[:, nc] = 1.0
    return M


def _eval_coil_grad_basis(coils, r, z):
    nc = len(coils)
    gr = np.zeros(nc + 1, dtype=float)
    gz = np.zeros(nc + 1, dtype=float)
    for k, (rc, zc, paired) in enumerate(coils):
        if paired:
            dr1, dz1 = green_grad(r, z, rc, +zc)
            dr2, dz2 = green_grad(r, z, rc, -zc)
            gr[k], gz[k] = -(dr1 + dr2), -(dz1 + dz2)
        else:
            dr, dz = green_grad(r, z, rc, zc)
            gr[k], gz[k] = -dr, -dz
    return gr, gz


# ---------------------------------------------------------------------------
# Main solver: Full-Box P2 delta-psi free-boundary continuation
# ---------------------------------------------------------------------------
def solve_free_boundary(g, poly, xn_tab, pprime_psiN, ffprime_psiN,
                        lc=0.06, n_outer=20, damping=0.5, lam=1e-5,
                        jorek_tanh_cutoff=True, wall_poly=None,
                        strike_weight=15.0, quiet=True):
    """Solve globally self-consistent free-boundary GS on the full EQDSK box.

    Parameters
    ----------
    g : dict
        Reference EQDSK dictionary (from ``gfile_io.read_eqdsk``).
    poly : (N, 2) array
        Reference LCFS contour polygon.
    xn_tab : 1D array
        Normalised flux grid [0, 1] on which pprime_psiN and ffprime_psiN live.
    pprime_psiN, ffprime_psiN : 1D arrays
        Target dp/dpsi_N and FF'(psi_N) = 0.5 d(F^2)/dpsi_N.
    lc : float
        P2 triangle size on the box (default 0.06 m -> 0.03 m P2 node spacing).
    n_outer : int
        Outer virtual-PF coil feedback iterations.
    damping : float
        Under-relaxation for coil current updates (0.5 gives monotone convergence).
    lam : float
        Tikhonov regularisation on virtual coil currents (in A^-2 * m^2 units).

    Returns
    -------
    dict with ``psi_grid`` [nZ, nR], ``psi_ax``, ``psi_bnd``, ``dpsi``,
    ``ip``, ``ip_ma``, ``ip_p``, ``ip_f``, ``axis_r``, ``axis_z``,
    ``xpoints_ref``, ``xpoints_new``, ``xpoint_drift_mm``, ``lcfs_rms_mm``,
    ``max_coil_kA``, ``updown_asym``, ``is_sym``.
    """
    R = np.asarray(g["R"], dtype=float)
    Z = np.asarray(g["Z"], dtype=float)
    psi_ref = np.asarray(g["psirz"], dtype=float)
    pax_ref = float(g["ssimag"])
    pbd_ref = float(g["ssibry"])
    dpsi_ref = pbd_ref - pax_ref
    s_flux = 1.0 if dpsi_ref > 0.0 else -1.0

    is_sym = is_updown_symmetric(Z, psi_ref, dpsi_ref)
    spl_ref = RectBivariateSpline(Z, R, psi_ref, kx=3, ky=3)
    xpts_ref = detect_xpoints(R, Z, psi_ref, pax_ref, pbd_ref,
                              rmaxis=g.get("rmaxis"), zmaxis=g.get("zmaxis"))
    ax_ref = xpts_ref["axis"]

    # Choose X-point anchor flux from the spline (exact on the 129x129 spline)
    x_anchors = []
    if is_sym and xpts_ref["upper"] is not None:
        x_anchors = [xpts_ref["upper"]]
    else:
        if xpts_ref["lower"] is not None:
            x_anchors.append(xpts_ref["lower"])
        if xpts_ref["upper"] is not None:
            x_anchors.append(xpts_ref["upper"])

    if x_anchors:
        pbd_spl_ref = float(np.mean([spl_ref(z, r)[0, 0] for r, z in x_anchors]))
    else:
        pbd_spl_ref = pbd_ref
    pax_spl_ref = float(spl_ref(ax_ref[1], ax_ref[0])[0, 0])

    # Core bounding box derived strictly from the reference LCFS & X-points
    poly = np.asarray(poly, dtype=float)
    r_lcfs_min = float(poly[:, 0].min())
    r_lcfs_max = float(poly[:, 0].max())
    r_pad = 0.06 * (r_lcfs_max - r_lcfs_min)
    r_core_min = max(float(R[0]), r_lcfs_min - r_pad)
    r_core_max = min(float(R[-1]), r_lcfs_max + r_pad)
    z_core_lo = (xpts_ref["lower"][1] if xpts_ref["lower"] is not None
                 else float(poly[:, 1].min()) - 0.05)
    z_core_up = (xpts_ref["upper"][1] if xpts_ref["upper"] is not None
                 else float(poly[:, 1].max()) + 0.05)

    # Limiter polygon (explicit wall_poly takes precedence over eqdsk rlim/zlim)
    if wall_poly is not None:
        wall_poly = np.asarray(wall_poly, dtype=float)
        if len(wall_poly) >= 2 and np.allclose(wall_poly[0], wall_poly[-1]):
            wall_poly = wall_poly[:-1]
    elif "rlim" in g and "zlim" in g and len(g["rlim"]) >= 3:
        wp = np.column_stack([g["rlim"], g["zlim"]])
        if np.allclose(wp[0], wp[-1]):
            wp = wp[:-1]
        if len(wp) >= 3:
            wall_poly = wp

    z_x_lo = xpts_ref["lower"][1] if xpts_ref["lower"] is not None else None
    z_x_up = xpts_ref["upper"][1] if xpts_ref["upper"] is not None else None
    z_min_ctrl = 0.0 if is_sym else None
    ctrl_r, ctrl_z, ctrl_gmag, is_leg = _extract_separatrix_controls(
        R, Z, psi_ref, spl_ref, pbd_spl_ref, wall_poly,
        z_min=z_min_ctrl, z_x_lo=z_x_lo, z_x_up=z_x_up,
    )
    strikes_ref_all = find_wall_strike_points(
        spl_ref, pbd_spl_ref, wall_poly, z_x_lo=z_x_lo, z_x_up=z_x_up, z_min=None)
    strikes_anchor = find_wall_strike_points(
        spl_ref, pbd_spl_ref, wall_poly, z_x_lo=z_x_lo, z_x_up=z_x_up, z_min=z_min_ctrl)
    if ctrl_r.size == 0:
        # Fallback to LCFS polygon vertices
        p_use = poly[poly[:, 1] >= -1e-6] if is_sym else poly
        idx = np.linspace(0, len(p_use) - 1, min(45, len(p_use)), dtype=int)
        ctrl_r = p_use[idx, 0]
        ctrl_z = np.maximum(p_use[idx, 1], 0.0) if is_sym else p_use[idx, 1]
        ctrl_gmag = np.array([
            max(float(np.hypot(spl_ref(z, r, dx=0, dy=1)[0, 0],
                               spl_ref(z, r, dx=1, dy=0)[0, 0])), 0.05)
            for r, z in zip(ctrl_r, ctrl_z)
        ])
        is_leg = np.zeros(ctrl_r.size, dtype=bool)

    # Build P2 mesh on full box (or upper half-box when up-down symmetric)
    z0_box = 0.0 if is_sym else float(Z[0])
    z1_box = float(Z[-1])
    _, basis, K, dirichlet, free, Rb, Zb = _build_p2_box(
        float(R[0]), float(R[-1]), z0_box, z1_box, lc=lc,
        half_sym=is_sym, quiet=quiet)
    lu = spla.splu(K[free][:, free].tocsc())
    K_fb = K[free][:, dirichlet]

    # Reference psi and reference plasma source RHS on P2 mesh
    psi_ref_b = np.array([float(spl_ref(z, r)[0, 0]) for r, z in zip(Rb, Zb)])
    xn_ref = np.linspace(0.0, 1.0, int(g["nr"]))
    dpr_ref = np.asarray(g["dpr"], dtype=float)
    df2_ref = np.asarray(g["df2"], dtype=float)
    dp_ref_spl = pbd_spl_ref - pax_spl_ref

    def _in_core_q(u_q, r_q, z_q, pbd_v):
        in_z = (z_q < z_core_up) if is_sym else ((z_q > z_core_lo) & (z_q < z_core_up))
        return (s_flux * (u_q - pbd_v) < 0.0) & in_z & (r_q > r_core_min) & (r_q < r_core_max)

    @LinearForm
    def rhs_ref_form(v, w):
        u_q = w["psi_r"]
        r_q = w.x[0]
        z_q = w.x[1]
        ic = _in_core_q(u_q, r_q, z_q, pbd_spl_ref)
        xnw = np.clip((u_q - pax_spl_ref) / dp_ref_spl, 0.0, 1.0)
        pp_q = np.where(ic, np.interp(xnw, xn_ref, dpr_ref), 0.0)
        fp_q = np.where(ic, np.interp(xnw, xn_ref, df2_ref), 0.0)
        return (MU0 * r_q * pp_q + fp_q / r_q) * v

    rhs_ref_b = asm(rhs_ref_form, basis, psi_r=basis.interpolate(psi_ref_b))

    # Virtual PF coil basis and regularized least-squares operator
    coils = _make_virtual_coils(R, Z, symmetric=is_sym)
    nc = len(coils)
    M_bc = _eval_coil_basis(coils, Rb[dirichlet], Zb[dirichlet])
    M_all = _eval_coil_basis(coils, Rb, Zb)
    M_ctrl = _eval_coil_basis(coils, ctrl_r, ctrl_z)

    # Geometric normal-displacement weighting: row i divided by |grad psi_ref|
    g_floor = 0.08 * float(np.median(ctrl_gmag))
    inv_g = 1.0 / np.maximum(ctrl_gmag, g_floor)
    # Give LCFS and divertor legs balanced geometric weight in meters
    w_pts = np.where(is_leg, 1.5, 2.0) / np.sqrt(max(ctrl_r.size, 1)) * inv_g

    if x_anchors:
        rx0, zx0 = x_anchors[0]
        M_x0 = _eval_coil_basis(coils, [rx0], [zx0])[0]
        P_x0 = basis.probes(np.array([[rx0], [zx0]]))
    else:
        M_x0 = M_ctrl[0]
        P_x0 = basis.probes(np.array([[ctrl_r[0]], [ctrl_z[0]]]))

    rows_A = [w_pts[:, None] * (M_ctrl - M_x0[None, :])]
    # Dedicated strike-point anchoring: pin psi(R_strike, Z_strike) == psi(X)
    # weighted by 1/|grad psi_ref| so strike points lock to ~1 mm with minimal
    # coil current penalty.
    st_r = np.array([p[0] for p in strikes_anchor], dtype=float)
    st_z = np.array([p[1] for p in strikes_anchor], dtype=float)
    if st_r.size > 0 and strike_weight > 0.0:
        st_gmag = np.array([
            max(float(np.hypot(spl_ref(z, r, dx=0, dy=1)[0, 0],
                               spl_ref(z, r, dx=1, dy=0)[0, 0])), g_floor)
            for r, z in zip(st_r, st_z)
        ])
        w_st = (float(strike_weight) / np.sqrt(st_r.size)) / st_gmag
        M_st = _eval_coil_basis(coils, st_r, st_z)
        rows_A.append(w_st[:, None] * (M_st - M_x0[None, :]))
    else:
        w_st = np.empty(0, dtype=float)

    w_xgrad = 40.0 / max(abs(dp_ref_spl), 1e-6)
    w_xval = 15.0 / max(abs(dp_ref_spl), 1e-6)
    for k_x, (rx, zx) in enumerate(x_anchors):
        gr_x, gz_x = _eval_coil_grad_basis(coils, rx, zx)
        rows_A.append(w_xgrad * gr_x[None, :])
        rows_A.append(w_xgrad * gz_x[None, :])
        if k_x > 0:
            # Pin secondary X-point to the same flux value as primary X-point
            Mx_k = _eval_coil_basis(coils, [rx], [zx])[0]
            rows_A.append(w_xval * (Mx_k - M_x0)[None, :])
    w_xbnd = 5.0 / max(abs(dp_ref_spl), 1e-6)
    rows_A.append(w_xbnd * M_x0[None, :])
    A_ls = np.vstack(rows_A)

    # Scale regularization cleanly against ||A_ls[:, :nc]||_F^2 / nc (dimensionless,
    # scale-invariant across devices, prevents alternating +/-MA coil ringing).
    col_energy = float(np.sum(A_ls[:, :nc] ** 2)) / max(nc, 1)
    lam_eff = float(lam) * col_energy
    reg = np.zeros((nc, nc + 1), dtype=float)
    for k in range(nc):
        reg[k, k] = np.sqrt(lam_eff)
    A_reg = np.vstack([A_ls, reg])
    ATA_inv_AT = np.linalg.solve(A_reg.T @ A_reg, A_ls.T)

    # Probe matrix to project P2 delta_psi onto the full 129x129 EQDSK grid
    RR, ZZ = np.meshgrid(R, Z)
    Z_probe = np.abs(ZZ.ravel()) if is_sym else ZZ.ravel()
    P_grid = basis.probes(np.vstack([RR.ravel(), Z_probe]))

    # Core axis search mask on P2 nodes
    ax_mask = ((np.abs(Zb - ax_ref[1]) < 0.35 * (z_core_up - z_core_lo))
               & (Rb > r_core_min + 0.1 * (r_core_max - r_core_min))
               & (Rb < r_core_max - 0.1 * (r_core_max - r_core_min)))

    dpsi_b = np.zeros(basis.N, dtype=float)
    c_vec = np.zeros(nc + 1, dtype=float)
    pax_c = pax_spl_ref
    pbd_c = pbd_spl_ref

    xn_arr = np.asarray(xn_tab, dtype=float)
    pp_arr = np.asarray(pprime_psiN, dtype=float)
    fp_arr = np.asarray(ffprime_psiN, dtype=float)
    if jorek_tanh_cutoff:
        # Match eqdsk2jorek.f90:451-452 separatrix cutoff on an extended grid
        # [0, 1.03] so the small tanh tail across psi_N = 1 matches JOREK.
        xn_ext = np.concatenate([xn_arr, np.linspace(1.002, 1.03, 15)])
        fp_ext = np.interp(xn_ext, xn_arr, fp_arr) * (
            0.5 - 0.5 * np.tanh((xn_ext - 1.0) / 0.005))
    else:
        xn_ext = xn_arr
        fp_ext = fp_arr

    for outer in range(n_outer):
        dbc = M_bc @ c_vec
        bc_rhs = K_fb @ dbc
        n_inner = 12 if outer >= n_outer - 5 else 6
        for _ in range(n_inner):
            psi_tot = psi_ref_b + dpsi_b
            dp = pbd_c - pax_c

            @LinearForm
            def rhs_new_form(v, w):
                u_q = w["psi_q"]
                r_q = w.x[0]
                z_q = w.x[1]
                ic_p = _in_core_q(u_q, r_q, z_q, pbd_c)
                if jorek_tanh_cutoff:
                    ic_f = _in_core_q(u_q, r_q, z_q, pbd_c + 0.025 * dp)
                else:
                    ic_f = ic_p
                xnw_p = np.clip((u_q - pax_c) / dp, 0.0, 1.0)
                xnw_f = np.clip((u_q - pax_c) / dp, 0.0, float(xn_ext[-1]))
                pp_q = np.where(ic_p, np.interp(xnw_p, xn_arr, pp_arr) / dp, 0.0)
                fp_q = np.where(ic_f, np.interp(xnw_f, xn_ext, fp_ext) / dp, 0.0)
                return (MU0 * r_q * pp_q + fp_q / r_q) * v

            rhs_d = asm(rhs_new_form, basis, psi_q=basis.interpolate(psi_tot)) - rhs_ref_b
            dn = dpsi_b.copy()
            dn[dirichlet] = dbc
            dn[free] = lu.solve(rhs_d[free] - bc_rhs)
            dpsi_b = 0.75 * dn + 0.25 * dpsi_b
            psi_tot = psi_ref_b + dpsi_b
            pax_c = float(psi_tot[ax_mask].min() if s_flux > 0 else psi_tot[ax_mask].max())
            pbd_c = float((P_x0 @ psi_tot)[0])

        # Exact 129x129 spline evaluation for coil feedback
        psi_g_cur = psi_ref + (P_grid @ dpsi_b).reshape(RR.shape)
        if is_sym:
            psi_g_cur = 0.5 * (psi_g_cur + psi_g_cur[::-1, :])
        sp_cur = RectBivariateSpline(Z, R, psi_g_cur, kx=3, ky=3)
        if x_anchors:
            px0 = float(sp_cur(x_anchors[0][1], x_anchors[0][0])[0, 0])
        else:
            px0 = float(sp_cur(ctrl_z[0], ctrl_r[0])[0, 0])
        p_ctrl = np.array([float(sp_cur(cz, cr)[0, 0]) for cr, cz in zip(ctrl_r, ctrl_z)])

        if outer < n_outer - 1:
            rows_b = [-w_pts * (p_ctrl - px0)]
            if st_r.size > 0 and strike_weight > 0.0:
                p_st = np.array([float(sp_cur(sz, sr)[0, 0]) for sr, sz in zip(st_r, st_z)])
                rows_b.append(-w_st * (p_st - px0))
            for k_x, (rx, zx) in enumerate(x_anchors):
                gxr = float(sp_cur(zx, rx, dx=0, dy=1)[0, 0])
                gxz = float(sp_cur(zx, rx, dx=1, dy=0)[0, 0])
                rows_b.append(np.array([-w_xgrad * gxr]))
                rows_b.append(np.array([-w_xgrad * gxz]))
                if k_x > 0:
                    pxk = float(sp_cur(zx, rx)[0, 0])
                    rows_b.append(np.array([-w_xval * (pxk - px0)]))
            rows_b.append(np.array([-w_xbnd * (px0 - pbd_spl_ref)]))
            b_ls = np.concatenate(rows_b)
            dc = ATA_inv_AT @ b_ls
            c_vec += damping * dc
            dpsi_b += damping * (M_all @ dc)
            psi_tot = psi_ref_b + dpsi_b
            pax_c = float(psi_tot[ax_mask].min() if s_flux > 0 else psi_tot[ax_mask].max())
            pbd_c = pbd_spl_ref

    # Final global field on the regular (R, Z) grid
    psi_grid = psi_ref + (P_grid @ dpsi_b).reshape(RR.shape)
    if is_sym:
        psi_grid = 0.5 * (psi_grid + psi_grid[::-1, :])

    # Final diagnostics from the converged global field
    spl_new = RectBivariateSpline(Z, R, psi_grid, kx=3, ky=3)
    xpts_new = detect_xpoints(R, Z, psi_grid, pax_c, pbd_c,
                              rmaxis=ax_ref[0], zmaxis=ax_ref[1])
    ax_new = xpts_new["axis"]
    psi_ax_new = float(spl_new(ax_new[1], ax_new[0])[0, 0])
    if x_anchors:
        found_x = [xpts_new[t] for t in ("lower", "upper") if xpts_new[t] is not None]
        if found_x:
            psi_bnd_new = float(np.mean([spl_new(z, r)[0, 0] for r, z in found_x]))
        else:
            psi_bnd_new = float(spl_new(x_anchors[0][1], x_anchors[0][0])[0, 0])
    else:
        psi_bnd_new = pbd_c
    dpsi_new = psi_bnd_new - psi_ax_new

    # Integrate Ip = ip_p + ip_f directly on the P2 mesh
    psi_tot = psi_ref_b + dpsi_b
    sym_mult = 2.0 if is_sym else 1.0

    @LinearForm
    def ip_p_form(v, w):
        u_q = w["psi_q"]
        r_q = w.x[0]
        z_q = w.x[1]
        ic = _in_core_q(u_q, r_q, z_q, psi_bnd_new)
        xnw = np.clip((u_q - psi_ax_new) / dpsi_new, 0.0, 1.0)
        pp_q = np.where(ic, np.interp(xnw, xn_arr, pp_arr) / dpsi_new, 0.0)
        return (-r_q * pp_q) * v

    @LinearForm
    def ip_f_form(v, w):
        u_q = w["psi_q"]
        r_q = w.x[0]
        z_q = w.x[1]
        ic_f = (_in_core_q(u_q, r_q, z_q, psi_bnd_new + 0.025 * dpsi_new)
                if jorek_tanh_cutoff else _in_core_q(u_q, r_q, z_q, psi_bnd_new))
        xnw_f = np.clip((u_q - psi_ax_new) / dpsi_new, 0.0, float(xn_ext[-1]))
        fp_q = np.where(ic_f, np.interp(xnw_f, xn_ext, fp_ext) / dpsi_new, 0.0)
        return (-fp_q / (MU0 * r_q)) * v

    ip_p = sym_mult * float(asm(ip_p_form, basis, psi_q=basis.interpolate(psi_tot)).sum())
    ip_f = sym_mult * float(asm(ip_f_form, basis, psi_q=basis.interpolate(psi_tot)).sum())
    ip_tot = ip_p + ip_f

    # X-point drifts and LCFS normal RMS (in mm)
    drifts_mm = {}
    for tag in ("lower", "upper"):
        if xpts_ref[tag] is not None and xpts_new[tag] is not None:
            r0_, z0_ = xpts_ref[tag]
            r1_, z1_ = xpts_new[tag]
            drifts_mm[tag] = dict(
                dR_mm=(r1_ - r0_) * 1e3,
                dZ_mm=(z1_ - z0_) * 1e3,
                dist_mm=float(np.hypot(r1_ - r0_, z1_ - z0_) * 1e3),
            )
    p_ctrl_final = np.array([float(spl_new(cz, cr)[0, 0]) for cr, cz in zip(ctrl_r, ctrl_z)])
    dn_mm = np.abs(p_ctrl_final - psi_bnd_new) / np.maximum(ctrl_gmag, g_floor) * 1e3
    lcfs_mask = ~is_leg
    lcfs_rms_mm = float(np.sqrt(np.mean(dn_mm[lcfs_mask] ** 2))) if lcfs_mask.any() else 0.0
    leg_rms_mm = float(np.sqrt(np.mean(dn_mm[is_leg] ** 2))) if is_leg.any() else 0.0
    updown_asym = (float(np.max(np.abs(psi_grid - psi_grid[::-1, :]))) / max(abs(dpsi_new), 1e-30)
                   if is_sym else None)

    strikes_new_all = find_wall_strike_points(
        spl_new, psi_bnd_new, wall_poly, z_x_lo=z_x_lo, z_x_up=z_x_up, z_min=None)
    strike_drift_mm = []
    if len(strikes_ref_all) == len(strikes_new_all):
        for (r0_, z0_), (r1_, z1_) in zip(strikes_ref_all, strikes_new_all):
            strike_drift_mm.append(dict(
                ref=[r0_, z0_], new=[r1_, z1_],
                dR_mm=(r1_ - r0_) * 1e3, dZ_mm=(z1_ - z0_) * 1e3,
                dist_mm=float(np.hypot(r1_ - r0_, z1_ - z0_) * 1e3),
            ))

    return dict(
        psi_grid=psi_grid,
        psi_ax=psi_ax_new,
        psi_bnd=psi_bnd_new,
        dpsi=dpsi_new,
        ip=ip_tot,
        ip_ma=ip_tot / 1e6,
        ip_p=ip_p,
        ip_f=ip_f,
        axis_r=float(ax_new[0]),
        axis_z=float(ax_new[1]),
        xpoints_ref=xpts_ref,
        xpoints_new=xpts_new,
        xpoint_drift_mm=drifts_mm,
        strike_points_ref=strikes_ref_all,
        strike_points_new=strikes_new_all,
        strike_drift_mm=strike_drift_mm,
        lcfs_rms_mm=lcfs_rms_mm,
        leg_rms_mm=leg_rms_mm,
        max_coil_kA=float(np.max(np.abs(c_vec[:-1])) / 1e3),
        updown_asym=updown_asym,
        is_sym=is_sym,
        iters=n_outer,
    )


# ---------------------------------------------------------------------------
# Independent JOREK-like wall-boundary GS verifier
# ---------------------------------------------------------------------------
def verify_wall_gs(g_new, g_ref=None, wall_poly=None, lc=0.055,
                   jorek_files=None, n_iter=25, quiet=True):
    """Independent full-wall P2 GS solve simulating JOREK startup (equil=.t.,
    freeboundary_equil=.f., RZ_grid_inside_wall=.t.).

    Reads ONLY the wall boundary values from ``g_new['psirz']`` and the profile
    columns from ``g_new`` (or the actual written ``jorek_density``,
    ``jorek_temperature``, ``jorek_ffprime`` files when ``jorek_files`` is
    given), solves GS inside the full asymmetric wall mesh (no symmetry forced),
    and measures the resulting X-point drift.
    """
    R = np.asarray(g_new["R"], dtype=float)
    Z = np.asarray(g_new["Z"], dtype=float)
    psi_in = np.asarray(g_new["psirz"], dtype=float)
    pax0 = float(g_new["ssimag"])
    pbd0 = float(g_new["ssibry"])
    dpsi0 = pbd0 - pax0
    s_flux = 1.0 if dpsi0 > 0.0 else -1.0

    if wall_poly is None:
        wp = np.column_stack([g_new["rlim"], g_new["zlim"]])
        if np.allclose(wp[0], wp[-1]):
            wp = wp[:-1]
        keep = [0]
        for i in range(1, len(wp)):
            if np.hypot(wp[i, 0] - wp[keep[-1], 0], wp[i, 1] - wp[keep[-1], 1]) > 1e-4:
                keep.append(i)
        wall_poly = wp[keep]

    spl_in = RectBivariateSpline(Z, R, psi_in, kx=3, ky=3)
    xpts_in = detect_xpoints(R, Z, psi_in, pax0, pbd0,
                             rmaxis=g_new.get("rmaxis"), zmaxis=g_new.get("zmaxis"))
    if g_ref is not None:
        xpts_ref = detect_xpoints(
            g_ref["R"], g_ref["Z"], g_ref["psirz"],
            float(g_ref["ssimag"]), float(g_ref["ssibry"]),
            rmaxis=g_ref.get("rmaxis"), zmaxis=g_ref.get("zmaxis"),
        )
    else:
        xpts_ref = xpts_in

    # Profile tables
    if jorek_files is not None:
        rho_d = np.loadtxt(jorek_files["density"])
        T_d = np.loadtxt(jorek_files["temperature"])
        ffp_d = np.loadtxt(jorek_files["ffprime"])
        xn_f = rho_d[:, 0]
        p_f = rho_d[:, 1] * T_d[:, 1] / MU0
        # Differentiate p on the core leg [0, 1] with CubicSpline (matching
        # rebuild.py and JOREK's spline profile derivative; SOL is constant -> dp=0)
        core_idx = xn_f <= 1.0 + 1e-9
        dp_dxn_f = np.zeros_like(p_f)
        dp_dxn_f[core_idx] = CubicSpline(
            xn_f[core_idx], p_f[core_idx], bc_type="not-a-knot"
        ).derivative()(xn_f[core_idx])
        ffp_phys_f = ffp_d[:, 1]
        use_phys_ffp = True
    else:
        xn_f = np.linspace(0.0, 1.0, int(g_new["nr"]))
        dp_dxn_f = np.asarray(g_new["dpr"], dtype=float) * dpsi0
        ffp_phys_f = np.asarray(g_new["df2"], dtype=float) * dpsi0
        use_phys_ffp = False

    _, basis, K, dirichlet, free, Rw, Zw = _build_p2_polygon(
        wall_poly, lc=lc, quiet=quiet)
    lu = spla.splu(K[free][:, free].tocsc())
    K_fb = K[free][:, dirichlet]

    psi_j = np.array([float(spl_in(z, r)[0, 0]) for r, z in zip(Rw, Zw)])
    psi_bc = psi_j[dirichlet].copy()
    bc_rhs = K_fb @ psi_bc

    ax_in = xpts_in["axis"]
    pax_j = float(spl_in(ax_in[1], ax_in[0])[0, 0])
    x_list = [xpts_in[t] for t in ("lower", "upper") if xpts_in[t] is not None]
    pbd_j = float(np.mean([spl_in(z, r)[0, 0] for r, z in x_list])) if x_list else pbd0

    z_lo_lim = (xpts_in["lower"][1] - 0.03) if xpts_in["lower"] is not None else float(Z[0])
    z_up_lim = (xpts_in["upper"][1] + 0.03) if xpts_in["upper"] is not None else float(Z[-1])
    r_lo_lim = float(wall_poly[:, 0].min()) - 0.02

    # Local probe grids around each X-point for saddle tracking
    probes = {}
    for tag in ("lower", "upper"):
        if xpts_in[tag] is not None:
            rx, zx = xpts_in[tag]
            rr = np.linspace(rx - 0.10, rx + 0.10, 21)
            zz = np.linspace(zx - 0.10, zx + 0.10, 21)
            RRl, ZZl = np.meshgrid(rr, zz)
            probes[tag] = (rr, zz, basis.probes(np.vstack([RRl.ravel(), ZZl.ravel()])), (rx, zx))

    ax_mask = np.abs(Zw - ax_in[1]) < 0.35
    for it in range(n_iter):
        dp = pbd_j - pax_j

        @LinearForm
        def lf(v, w):
            u_q = w["psi_q"]
            r_q = w.x[0]
            z_q = w.x[1]
            in_box = (z_q > z_lo_lim) & (z_q < z_up_lim) & (r_q > r_lo_lim)
            ic_p = (s_flux * (u_q - pbd_j) < 0.0) & in_box
            margin = 0.025 * abs(dp) if use_phys_ffp else 0.0
            ic_f = (s_flux * (u_q - pbd_j) < margin) & in_box
            xnw_p = np.clip((u_q - pax_j) / dp, 0.0, 1.0)
            xnw_f = np.clip((u_q - pax_j) / dp, 0.0, float(xn_f[-1]))
            pp_q = np.where(ic_p, np.interp(xnw_p, xn_f, dp_dxn_f) / dp, 0.0)
            if use_phys_ffp:
                fp_q = np.where(ic_f, np.interp(xnw_f, xn_f, ffp_phys_f), 0.0)
            else:
                fp_q = np.where(ic_f, np.interp(xnw_f, xn_f, ffp_phys_f) / dp, 0.0)
            return (MU0 * r_q * pp_q + fp_q / r_q) * v

        rhs = asm(lf, basis, psi_q=basis.interpolate(psi_j))
        pn = psi_j.copy()
        pn[dirichlet] = psi_bc
        pn[free] = lu.solve(rhs[free] - bc_rhs)
        psi_j = 0.75 * pn + 0.25 * psi_j
        pax_j = float(psi_j[ax_mask].min() if s_flux > 0 else psi_j[ax_mask].max())

        if (it % 4 == 3 or it == n_iter - 1) and probes:
            pvals = []
            for tag, (rr, zz, P_mat, (rx, zx)) in probes.items():
                sp = RectBivariateSpline(zz, rr, (P_mat @ psi_j).reshape(zz.size, rr.size), kx=3, ky=3)
                sx = _find_stationary(sp, rx, zx)
                if sx is not None:
                    pvals.append(float(sp(sx[1], sx[0])[0, 0]))
            if pvals:
                pbd_j = float(np.mean(pvals))

    x_final = {}
    x_psi = {}
    drift_vs_ref = {}
    for tag, (rr, zz, P_mat, (rx, zx)) in probes.items():
        sp = RectBivariateSpline(zz, rr, (P_mat @ psi_j).reshape(zz.size, rr.size), kx=3, ky=3)
        sx = _find_stationary(sp, rx, zx)
        x_final[tag] = sx
        if sx is not None:
            x_psi[tag] = float(sp(sx[1], sx[0])[0, 0])
            if xpts_ref.get(tag) is not None:
                r0_, z0_ = xpts_ref[tag]
                drift_vs_ref[tag] = dict(
                    dR_mm=(sx[0] - r0_) * 1e3,
                    dZ_mm=(sx[1] - z0_) * 1e3,
                    dist_mm=float(np.hypot(sx[0] - r0_, sx[1] - z0_) * 1e3),
                )

    x_sym_dpsi_n = None
    if "lower" in x_psi and "upper" in x_psi:
        x_sym_dpsi_n = abs(x_psi["upper"] - x_psi["lower"]) / max(abs(pbd_j - pax_j), 1e-30)

    return dict(
        xpoints=x_final,
        drift_vs_ref_mm=drift_vs_ref,
        x_psi_n_diff=x_sym_dpsi_n,
        dpsi=float(pbd_j - pax_j),
    )


def wall_dpsi_limits(R, Z, psi, psi_ax, psi_bnd, wall_poly,
                     axis_rz=None, n_sub=40, tol=1e-4, source="wall_file"):
    """Compute JOREK first-wall safety ceilings for dPSI_inner / dPSI_outer / dPSI_private.

    In JOREK's ``define_flux_values.f90``:
      - outermost outer SOL surface:   psi_N = (1 + dPSI_outer)^2
      - outermost inner SOL surface:   psi_N = (1 + dPSI_inner)^2
      - outermost private surface:     psi_N = (1 - dPSI_private)^2

    Along each wall arc between consecutive separatrix strike points, a flux
    surface stays topologically intact (single continuous open curve between
    targets, without grazing a baffle nose, midplane wall, or private dome
    protrusion) iff its psi_N stays strictly inside the limiting interior
    extremum of psi_N on that arc.
    """
    if wall_poly is None or len(wall_poly) < 3:
        return None
    poly = np.asarray(wall_poly, dtype=float)
    if len(poly) >= 2 and np.allclose(poly[0], poly[-1]):
        poly = poly[:-1]
    if len(poly) < 3:
        return None

    R = np.asarray(R, dtype=float)
    Z = np.asarray(Z, dtype=float)
    psi = np.asarray(psi, dtype=float)
    dpsi = float(psi_bnd) - float(psi_ax)
    if abs(dpsi) < 1e-14:
        return None

    spl = RectBivariateSpline(Z, R, psi, kx=3, ky=3)
    if axis_rz is None:
        xp = detect_xpoints(R, Z, psi, psi_ax, psi_bnd)
        ax_r, ax_z = xp["axis"]
    else:
        ax_r, ax_z = float(axis_rz[0]), float(axis_rz[1])

    # Densify closed wall loop
    segs = []
    n = len(poly)
    for i in range(n):
        a = poly[i]
        b = poly[(i + 1) % n]
        t = np.linspace(0.0, 1.0, n_sub, endpoint=False)
        segs.append(a[None, :] + t[:, None] * (b - a)[None, :])
    pts = np.vstack(segs)
    pn = (spl.ev(pts[:, 1], pts[:, 0]) - float(psi_ax)) / dpsi

    i_wmax = int(np.argmax(pn))
    out = {
        "source": str(source),
        "n_strikes": 0,
        "topology": "limiter",
        "psi_n_wall_max": float(pn[i_wmax]),
        "psi_n_wall_max_rz": [float(pts[i_wmax, 0]), float(pts[i_wmax, 1])],
    }

    # Locate exact separatrix (psi_N == 1) crossings along the closed wall loop
    m = len(pts)
    crossings = []
    for i in range(m):
        j = (i + 1) % m
        a = pn[i] - 1.0
        b = pn[j] - 1.0
        if a == 0.0:
            rc, zc = float(pts[i, 0]), float(pts[i, 1])
            s_idx = float(i)
        elif a * b < 0.0:
            t = -a / (b - a)
            rc = float(pts[i, 0] + t * (pts[j, 0] - pts[i, 0]))
            zc = float(pts[i, 1] + t * (pts[j, 1] - pts[i, 1]))
            s_idx = float(i) + float(t)
        else:
            continue
        if all(np.hypot(rc - c[1], zc - c[2]) > 2e-3 for c in crossings):
            crossings.append((s_idx, rc, zc))

    n_st = len(crossings)
    out["n_strikes"] = n_st
    if n_st < 2:
        # Limiter plasma: safe SOL ceiling is min psi_N on the wall
        i_min = int(np.argmin(pn))
        p_min = float(pn[i_min])
        d_max = float(np.sqrt(max(p_min, 1.0)) - 1.0)
        out["sol"] = {
            "psi_n_limit": p_min,
            "dpsi_max": d_max,
            "dpsi_recommended": 0.75 * d_max,
            "limit_rz": [float(pts[i_min, 0]), float(pts[i_min, 1])],
        }
        return out

    out["topology"] = ("double-null" if n_st == 4
                       else ("single-null" if n_st == 2 else "multi-strike"))

    # Slice loop into open arcs between consecutive crossings
    crossings.sort(key=lambda c: c[0])
    sol_arcs = []
    priv_arcs = []
    for k in range(n_st):
        s0, r0, z0 = crossings[k]
        s1, r1, z1 = crossings[(k + 1) % n_st]
        i0 = int(np.floor(s0)) + 1
        i1 = int(np.floor(s1))
        if k < n_st - 1:
            idxs = np.arange(i0, i1 + 1, dtype=int) % m
        else:
            idxs = np.arange(i0, i1 + 1 + m, dtype=int) % m
        if idxs.size < 3:
            continue
        arc_pts = np.vstack([[r0, z0], pts[idxs], [r1, z1]])
        arc_pn = np.concatenate([[1.0], pn[idxs], [1.0]])
        med = float(np.median(arc_pn[1:-1]))
        if med > 1.0:
            sol_arcs.append((arc_pts, arc_pn))
        else:
            priv_arcs.append((arc_pts, arc_pn))

    def _sol_limit(arc_pts, arc_pn, rec_frac):
        # Scan inward from each strike point to the first shoulder peak
        n_a = len(arc_pn)
        pk_l, il = arc_pn[0], 0
        for k in range(1, n_a):
            if arc_pn[k] > pk_l:
                pk_l, il = arc_pn[k], k
            elif pk_l - arc_pn[k] > tol:
                break
        pk_r, ir = arc_pn[-1], n_a - 1
        for k in range(n_a - 2, -1, -1):
            if arc_pn[k] > pk_r:
                pk_r, ir = arc_pn[k], k
            elif pk_r - arc_pn[k] > tol:
                break
        if il < ir:
            j = il + int(np.argmin(arc_pn[il:ir + 1]))
        else:
            j = int(np.argmax(arc_pn))
        p_lim = float(arc_pn[j])
        d_max = float(np.sqrt(max(p_lim, 1.0)) - 1.0)
        return {
            "psi_n_limit": p_lim,
            "dpsi_max": d_max,
            "dpsi_recommended": rec_frac * d_max,
            "limit_rz": [float(arc_pts[j, 0]), float(arc_pts[j, 1])],
        }

    def _priv_limit(arc_pts, arc_pn, rec_frac=0.75):
        # Scan inward from each strike point to the first private valley trough
        n_a = len(arc_pn)
        tr_l, il = arc_pn[0], 0
        for k in range(1, n_a):
            if arc_pn[k] < tr_l:
                tr_l, il = arc_pn[k], k
            elif arc_pn[k] - tr_l > tol:
                break
        tr_r, ir = arc_pn[-1], n_a - 1
        for k in range(n_a - 2, -1, -1):
            if arc_pn[k] < tr_r:
                tr_r, ir = arc_pn[k], k
            elif arc_pn[k] - tr_r > tol:
                break
        if il < ir:
            # Dome nose between two valleys limits private flux surfaces
            j = il + int(np.argmax(arc_pn[il:ir + 1]))
        else:
            j = int(np.argmin(arc_pn))
        p_lim = float(arc_pn[j])
        d_max = float(1.0 - np.sqrt(max(min(p_lim, 1.0), 0.0)))
        return {
            "psi_n_limit": p_lim,
            "dpsi_max": d_max,
            "dpsi_recommended": rec_frac * d_max,
            "limit_rz": [float(arc_pts[j, 0]), float(arc_pts[j, 1])],
        }

    if len(sol_arcs) == 2:
        sol_arcs.sort(key=lambda item: float(np.mean(item[0][1:-1, 0])))
        out["inner"] = _sol_limit(sol_arcs[0][0], sol_arcs[0][1], rec_frac=0.75)
        out["outer"] = _sol_limit(sol_arcs[1][0], sol_arcs[1][1], rec_frac=0.80)
    elif len(sol_arcs) == 1:
        out["sol"] = _sol_limit(sol_arcs[0][0], sol_arcs[0][1], rec_frac=0.80)
    elif len(sol_arcs) > 2:
        sol_arcs.sort(key=lambda item: float(np.mean(item[0][1:-1, 0])))
        out["inner"] = _sol_limit(sol_arcs[0][0], sol_arcs[0][1], rec_frac=0.75)
        out["outer"] = _sol_limit(sol_arcs[-1][0], sol_arcs[-1][1], rec_frac=0.80)

    for arc_pts, arc_pn in priv_arcs:
        z_mean = float(np.mean(arc_pts[1:-1, 1]))
        key = "private_lower" if z_mean < ax_z else "private_upper"
        out[key] = _priv_limit(arc_pts, arc_pn)

    return out
