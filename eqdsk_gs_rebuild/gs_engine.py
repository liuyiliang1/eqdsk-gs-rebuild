# -*- coding: utf-8 -*-
"""gs_engine.py - fixed-boundary Grad-Shafranov on the LCFS domain.

Replaces the retired finite-difference attempt entirely (that module is gone;
``contour.py`` carries the one piece of it that is still on the production
path).  The domain is the LCFS polygon
itself, meshed by gmsh: no staircase mask, and the X-point corner is resolved
by the mesher rather than by a finite-difference stencil.

THE ONE THING THAT IS EASY TO GET WRONG
    Profiles are tabulated in psi_N, which is dimensionless, so a profile
    derivative is d/dpsi_N and NOT d/dpsi_phys.  Feeding a gfile's dpr column
    straight in and then changing Delta_psi silently changes the pressure
    SHAPE.  Everything below stores d?/dpsi_N and converts at the single point
    of use, using the current Delta_psi.

    Second: Delta_psi is NOT a free gauge.  A step16 measurement with a forced
    rescale ("regauge") injected a (lam-1) spurious source and left the PDE
    residual at 6.5; removing it brought the residual to 5.0e-12.  Here
    Delta_psi is an OUTPUT carried by the iteration.

GOVERNING EQUATION (weak form; the load carries 1/R -- proven in tests/step14)
    int (grad psi . grad v)/R dA = int (mu0 R p'(psi) + FF'(psi)/R) v dA
    j_phi = -R p'(psi) - FF'(psi)/(mu0 R)        Ip = int j_phi dA
"""
import numpy as np
import scipy.sparse.linalg as spla
from scipy.spatial import cKDTree
from skfem import asm, LinearForm

from . import gs_fem as F
from .const import MU0


def bilinear(R, Z, Fq, Rq, Zq):
    """Bilinear sample of a ``[Z, R]`` grid, clamped to the grid edge."""
    nr, nz = R.size, Z.size
    i = np.clip(np.searchsorted(R, Rq) - 1, 0, nr - 2)
    j = np.clip(np.searchsorted(Z, Zq) - 1, 0, nz - 2)
    tr = np.clip((Rq - R[i]) / (R[i + 1] - R[i]), 0.0, 1.0)
    tz = np.clip((Zq - Z[j]) / (Z[j + 1] - Z[j]), 0.0, 1.0)
    return (Fq[j, i] * (1 - tr) * (1 - tz) + Fq[j, i + 1] * tr * (1 - tz)
            + Fq[j + 1, i] * (1 - tr) * tz + Fq[j + 1, i + 1] * tr * tz)


class LCFSDomain(object):
    """LCFS polygon -> gmsh mesh -> stiffness  int grad u . grad v / R  (+ Dirichlet set)."""

    def __init__(self, poly, lc=0.03, quiet=True):
        self.poly = np.asarray(poly, dtype=float)
        self.mesh, self.boundary_facets = F.mesh_polygon(self.poly, lc, quiet=quiet)
        self.basis, self.K, self.dirichlet = F.assemble_gs(self.mesh, self.boundary_facets)
        self.n = self.basis.N
        self.free = np.setdiff1d(np.arange(self.n), self.dirichlet)
        self.R = np.asarray(self.mesh.p[0], dtype=float)
        self.Z = np.asarray(self.mesh.p[1], dtype=float)

        @LinearForm
        def _one(v, w):
            return v

        self.ones = np.asarray(asm(_one, self.basis), dtype=float)   # sums to area
        self.area = float(self.ones.sum())
        self._tree = cKDTree(np.column_stack([self.R, self.Z]))
        # representative element size h = sqrt(2*A/nelem), used to step rays in
        # the contour tracer at a quarter of an element
        self.h = float(np.sqrt(2.0 * self.area / max(self.mesh.t.shape[1], 1)))

        # precompute padded incident-element table for vectorized P1 lookup
        inc_lists = [[] for _ in range(self.n)]
        t = self.mesh.t
        for e in range(t.shape[1]):
            for nid in t[:, e]:
                inc_lists[nid].append(e)
        max_deg = max((len(v) for v in inc_lists), default=1)
        self._inc = np.full((self.n, max_deg), -1, dtype=int)
        for nid, v in enumerate(inc_lists):
            if v:
                self._inc[nid, :len(v)] = v

    def p1_field(self, nodal):
        """Exact P1 interpolant of a nodal field -> callable (Rx, Zx) -> values.

        Vectorised over query batches: maps each query point to its nearest
        node via cKDTree, tests all incident triangles in parallel via
        barycentric coordinates, and falls back to the nearest node value for
        points outside the mesh.
        """
        p = self.mesh.p
        t = self.mesh.t
        nodal = np.asarray(nodal, dtype=float)
        x0 = p[0, t[0]]
        y0 = p[1, t[0]]
        x1 = p[0, t[1]]
        y1 = p[1, t[1]]
        x2 = p[0, t[2]]
        y2 = p[1, t[2]]
        den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        ok_tri = np.abs(den) >= 1e-20
        inv_den = np.where(ok_tri, 1.0 / np.where(ok_tri, den, 1.0), 0.0)
        u0 = nodal[t[0]]
        u1 = nodal[t[1]]
        u2 = nodal[t[2]]
        inc = self._inc

        def field(Rq, Zq):
            Rq = np.atleast_1d(np.asarray(Rq, dtype=float))
            Zq = np.atleast_1d(np.asarray(Zq, dtype=float))
            pts = np.column_stack([Rq, Zq])
            _, nids = self._tree.query(pts)
            els = inc[nids]                         # (Nq, max_deg)
            valid_slot = els >= 0
            safe_el = np.where(valid_slot, els, 0)

            rx = Rq[:, None]
            zx = Zq[:, None]
            ex0, ey0 = x0[safe_el], y0[safe_el]
            ex1, ey1 = x1[safe_el], y1[safe_el]
            ex2, ey2 = x2[safe_el], y2[safe_el]
            idn = inv_den[safe_el]

            a = ((ey1 - ey2) * (rx - ex2) + (ex2 - ex1) * (zx - ey2)) * idn
            b = ((ey2 - ey0) * (rx - ex2) + (ex0 - ex2) * (zx - ey2)) * idn
            c = 1.0 - a - b
            hit = valid_slot & ok_tri[safe_el] & (a >= -1e-10) & (b >= -1e-10) & (c >= -1e-10)
            any_hit = hit.any(axis=1)
            first = np.argmax(hit, axis=1)
            idx_q = np.arange(Rq.size)
            el_pick = safe_el[idx_q, first]
            val_hit = (a[idx_q, first] * u0[el_pick]
                       + b[idx_q, first] * u1[el_pick]
                       + c[idx_q, first] * u2[el_pick])
            return np.where(any_hit, val_hit, nodal[nids])

        return field

    def solve(self, rhs, psi_bnd):
        """Dirichlet elimination done by hand (skfem.utils.condense changed arity)."""
        u = np.full(self.n, float(psi_bnd))
        if self.free.size:
            bc = self.K[self.free][:, self.dirichlet]
            u[self.free] = spla.spsolve(
                self.K[self.free][:, self.free].tocsc(),
                rhs[self.free] - bc @ np.full(self.dirichlet.size, float(psi_bnd)))
        return u

    def sample(self, nodal, pts):
        """Nearest-node sample (P1 fields are C0, adequate on contours)."""
        _, idx = self._tree.query(pts)
        return nodal[idx]

    def nodal_gradient(self, psi):
        """P1 element gradients averaged onto nodes (kinder than FD near the X-point).

        P1 DERIVATION -- I got this wrong once and it cost a whole debug cycle,
        so the exact form is recorded here.  Barycentric coords on the reference
        triangle are N0 = 1-u-v, N1 = u, N2 = v with
            [u,v]^T = J^{-1} (x - x0),    J = [ [x1-x0, x2-x0], [y1-y0, y2-y0] ].
        Hence grad N1, grad N2 are the ROWS of J^{-1} and
            grad psi = psi0 grad N0 + psi1 grad N1 + psi2 grad N2
                     = J^{-T} [ psi1 - psi0 ; psi2 - psi0 ].
        The product has to be ``J^{-T} * diffs``.  Writing it as ``diffs @ J^{-T}``
        gives ``J^{-1} * diffs`` instead -- a transposed gradient, which for a
        LINEAR field (where P1 is exact) produced an error of 3.175 instead of
        machine zero.  Verified on a skewed single triangle in tests/step25_grad_math.py.
        """
        grad = np.zeros((self.n, 2))
        cnt = np.zeros(self.n)
        p = self.mesh.p
        for e in range(self.mesh.t.shape[1]):
            ids = self.mesh.t[:, e]
            T = np.array([[p[0, ids[1]] - p[0, ids[0]], p[0, ids[2]] - p[0, ids[0]]],
                          [p[1, ids[1]] - p[1, ids[0]], p[1, ids[2]] - p[1, ids[0]]]])
            det = np.linalg.det(T)
            if abs(det) < 1e-18:
                continue
            g = np.array([psi[ids[1]] - psi[ids[0]], psi[ids[2]] - psi[ids[0]]])
            # J^{-T} * diffs  (NOT diffs @ J^{-T})
            grad[ids] += np.linalg.solve(T.T, g)
            cnt[ids] += 1.0
        return grad / np.where(cnt > 0, cnt, 1.0)[:, None]


def assemble_load(dom, psi, psi_ax, psi_bnd, xn_tab, pprime_psiN, ffprime_psiN):
    """int (mu0 R p'(psi) + FF'(psi)/R) v dA, profiles converted from d/dpsi_N.

    This is the ONLY place the psi_N -> psi_phys derivative conversion happens.

    psi_N is clamped to [0, 1].  The domain IS the closed flux region, so a node
    outside that range is a discretisation artefact; letting it read the table
    endpoint turns a ~1e-3 geometric error into a runaway source (measured:
    psi_N reached -407 and Ip -5893 MA without the clamp).
    """
    dpsi = psi_bnd - psi_ax
    xn = np.clip((psi - psi_ax) / dpsi, 0.0, 1.0)
    pp = np.interp(xn, xn_tab, pprime_psiN) / dpsi
    fp = np.interp(xn, xn_tab, ffprime_psiN) / dpsi
    coef = MU0 * dom.R * pp + fp / dom.R
    u = dom.basis.interpolate(coef)

    @LinearForm
    def lform(v, w):
        return u * v

    return asm(lform, dom.basis)


def make_guess(dom, psi_bnd, dpsi_ref, psi_n_ref):
    """Starting field: DESCEND from the boundary towards the axis.

    ``psi = psi_bnd - dpsi_ref*(1 - psi_n_ref)``, i.e. psi_n_ref = 1 gives
    psi_bnd and psi_n_ref = 0 gives the axis.  The first version of this had the
    sign the other way round (psi = psi_bnd + dpsi_ref*psi_n_ref, so psi climbed
    ABOVE the boundary value); with the load now divided by Delta_psi that
    produced Delta_psi = -7e-4 and a divergent iteration.
    """
    xn = np.clip(np.asarray(psi_n_ref, dtype=float), 0.0, 1.0)
    psi = psi_bnd - dpsi_ref * (1.0 - xn)
    psi[dom.dirichlet] = psi_bnd
    return psi


def solve_fixed_boundary(dom, psi_bnd, xn_tab, pprime_psiN, ffprime_psiN,
                         psi_guess, tol=1e-11, maxit=200, alpha=0.8, verbose=False):
    """Under-relaxed Picard iteration with Dirichlet psi = psi_bnd on the LCFS.

    ``psi_guess`` is required: Delta* annihilates both constants and R^2, so
    starting from psi = const would sit in the null space forever.

    ``alpha`` must be < 1.  Measured on the reference case at alpha = 1 the
    iteration is a period-2 limit cycle (change stuck at 9.6e-4 for 120
    iterations) because the source is divided by Delta_psi and Delta_psi
    depends on the solution -- a positive feedback with gain > 1.  At
    alpha = 0.8 it converges in 37 iterations, and alphas 0.2-0.8 all reach the
    SAME fixed point (psi_ax -6.500497e-01, Ip 3.0030 MA), which is what makes
    the result trustworthy rather than a function of the damping.
    """
    psi = np.asarray(psi_guess, dtype=float).copy()
    psi[dom.dirichlet] = psi_bnd
    psi_ax = float(psi[dom.free].min())
    psi_bnd = float(psi_bnd)

    ch = np.inf
    it = 0
    for it in range(1, maxit + 1):
        rhs = assemble_load(dom, psi, psi_ax, psi_bnd, xn_tab, pprime_psiN, ffprime_psiN)
        new = dom.solve(rhs, psi_bnd)
        upd = psi + alpha * (new - psi)
        upd[dom.dirichlet] = psi_bnd
        ch = float(np.max(np.abs(upd - psi)) / max(float(np.max(np.abs(psi))), 1e-30))
        psi = upd
        psi_ax = float(psi[dom.free].min())
        if verbose and (it <= 3 or it % 10 == 0):
            print(f"    it {it:3d}  change {ch:.3e}  psi_ax {psi_ax:.6e}")
        if ch < tol:
            break

    return finish(dom, psi, psi_ax, psi_bnd, xn_tab, pprime_psiN, ffprime_psiN,
                  iters=it, change=ch)


def f_from_ffprime(xn_tab, ffprime_psiN, f0):
    """F(psi_N) = sqrt(F0^2 + 2 * int_0^psi_N FF' dpsi_N).

    ``f0`` is F on the magnetic axis (units T*m), i.e. R*B_phi at the axis.
    F must stay real: if the integral drives the bracket negative the FF'
    profile is not admissible for that F0, and that is a real physical
    complaint -- raise rather than return nan.
    """
    xn = np.asarray(xn_tab, dtype=float)
    ff = np.asarray(ffprime_psiN, dtype=float)
    integ = np.concatenate([[0.0], np.cumsum(0.5 * (ff[1:] + ff[:-1]) * np.diff(xn))])
    arg = f0 ** 2 + 2.0 * integ
    if arg.min() <= 0.0:
        raise ValueError("F^2 goes negative at psi_N %.4f: FF' not admissible for F0 = %.6g"
                         % (xn[int(np.argmin(arg))], f0))
    sign = -1.0 if float(f0) < 0.0 else 1.0
    return sign * np.sqrt(arg)


def f_from_ffprime_edge(xn_tab, ffprime_psiN, f_edge):
    """F(psi_N) anchored at the LCFS vacuum toroidal field F(1) = f_edge = R0*B_T0.

    In a tokamak the external TF coils fix F(1) = R0 * B_T0 at the separatrix;
    plasma paramagnetism / diamagnetism shifts F(0) on axis, not the vacuum
    field outside.  Anchoring at the edge guarantees F(1) matches rzero*bcentr
    and JOREK's namelist F0 exactly:
        F(psi_N)^2 = f_edge^2 - 2 * int_{psi_N}^1 FF'(s) ds .
    """
    xn = np.asarray(xn_tab, dtype=float)
    ff = np.asarray(ffprime_psiN, dtype=float)
    integ = np.concatenate([[0.0], np.cumsum(0.5 * (ff[1:] + ff[:-1]) * np.diff(xn))])
    arg = float(f_edge) ** 2 - 2.0 * (integ[-1] - integ)
    if arg.min() <= 0.0:
        raise ValueError("F^2 goes negative at psi_N %.4f: FF' not admissible for F_edge = %.6g"
                         % (xn[int(np.argmin(arg))], f_edge))
    sign = -1.0 if float(f_edge) < 0.0 else 1.0
    return sign * np.sqrt(arg)


def finish(dom, psi, psi_ax, psi_bnd, xn_tab, pprime_psiN, ffprime_psiN,
           iters=None, change=None):
    """Package the solution.

    SIGN OF j_phi -- settled by step22 from three independent columns of the
    reference g-file (they disagree with naive reasoning, so do not rederive
    this from scratch):

        Delta*psi = mu0 R^2 p' + FF'                      (wiki gs_tutorial)
        mu0 j_phi = -(Delta*psi)/R = -mu0 R p' - FF'/R
        =>  j_phi = -R p' - FF'/(mu0 R)

    Verification on the in-house reference g-file: dpr < 0 and df2 < 0
    everywhere in the core, so ``-R p' - FF'/(mu0 R)`` is POSITIVE at the axis
    (+6.3135e+06 A/m2), which matches the file's own ``xip = +3.0 MA``.
    (I once "simplified" this to +R p' + FF'/(mu0 R) and instantly got Ip
    = -3.92 MA -- a sign flip that looks like a factor-of-two error.)

    UNITS:
      ``ip``      AMPERES  (area integral of j_phi)
      ``ip_ma``   MEGA-AMPERES
      ``ip_p``    the part of Ip carried by the pressure term  -R p'
      ``ip_f``    the part carried by the poloidal-current term FF'/(mu0 R)
    The split matters because rescaling FF' by k moves ONLY ``ip_f``; the naive
    ``k = Ip_target/Ip`` treats the whole current as proportional to FF' and
    over-corrects.

    ``dom.ones`` are lumped P1 weights: sum(ones) = area.
    """
    dpsi = psi_bnd - psi_ax
    xn = np.clip((psi - psi_ax) / dpsi, 0.0, 1.0)
    pp = np.interp(xn, xn_tab, pprime_psiN) / dpsi
    fp = np.interp(xn, xn_tab, ffprime_psiN) / dpsi
    jphi = -dom.R * pp - fp / (MU0 * dom.R)

    ip_p = float(np.dot(-dom.R * pp, dom.ones))
    ip_f = float(np.dot(-fp / (MU0 * dom.R), dom.ones))
    ip = ip_p + ip_f

    rhs = assemble_load(dom, psi, psi_ax, psi_bnd, xn_tab, pprime_psiN, ffprime_psiN)
    res = float(np.max(np.abs((dom.K @ psi)[dom.free] - rhs[dom.free])))
    scale = float(np.max(np.abs(rhs[dom.free]))) or 1.0

    return dict(psi=psi, psi_ax=psi_ax, psi_bnd=psi_bnd, dpsi=dpsi, psi_n=xn,
                ip=ip, ip_ma=ip / 1e6, ip_p=ip_p, ip_f=ip_f, jphi=jphi,
                iters=iters, change=change,
                residual=res, residual_rel=res / scale)


def trace_contour(dom, psi, level, ntheta=720, rmax=None, seed=None,
                  inside_sign=-1.0, fld=None):
    """Closed contour of ``psi`` at ``level``, seeded at the MAGNETIC AXIS."""
    inside = (inside_sign * (psi - level)) >= 0.0
    if not inside.any():
        return None

    if seed is None:
        k = int(dom.free[np.argmax(inside_sign * psi[dom.free])])
        r0, z0 = float(dom.R[k]), float(dom.Z[k])
    else:
        r0, z0 = float(seed[0]), float(seed[1])

    k_seed = int(np.argmin(np.abs(dom.R - r0) + np.abs(dom.Z - z0)))
    if not inside[k_seed]:
        return None

    r_max = rmax if rmax is not None else float(np.max(np.hypot(dom.R - r0, dom.Z - z0)))
    th = np.linspace(0.0, 2.0 * np.pi, ntheta, endpoint=False)
    ct, st = np.cos(th), np.sin(th)
    if fld is None:
        fld = dom.p1_field(psi)

    step = max(r_max / 600.0, dom.h * 0.4)
    rr = np.arange(0.0, r_max + step, step)
    px = r0 + ct[:, None] * rr[None, :]
    pz = z0 + st[:, None] * rr[None, :]
    vals = fld(px.ravel(), pz.ravel()).reshape(ntheta, rr.size)
    out_mask = (inside_sign * (vals - level)) < 0.0
    has_out = out_mask.any(axis=1)
    first_out = np.argmax(out_mask, axis=1)
    ok = has_out & (first_out > 0)

    if ok.sum() < 8:
        return None

    ct_ok = ct[ok]
    st_ok = st[ok]
    m_ok = first_out[ok]
    lo = rr[m_ok - 1].copy()
    hi = rr[m_ok].copy()
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        v_mid = fld(r0 + mid * ct_ok, z0 + mid * st_ok)
        in_mid = (inside_sign * (v_mid - level)) >= 0.0
        lo = np.where(in_mid, mid, lo)
        hi = np.where(in_mid, hi, mid)
    r_hit = 0.5 * (lo + hi)
    poly = np.column_stack([r0 + r_hit * ct_ok, z0 + r_hit * st_ok])
    ang = np.arctan2(poly[:, 1] - z0, poly[:, 0] - r0)
    poly = poly[np.argsort(ang)]

    rr_p = np.hypot(poly[:, 0] - r0, poly[:, 1] - z0)
    rr_min = float(rr_p.min())
    if rr_min <= 0.0 or float(rr_p.max()) / rr_min > 12.0:
        return None
    return poly


def q_profile(dom, psi, psi_ax, psi_bnd, f_of_xn, levels=None, n_psi=40):
    """q(psi_N) = (F/2pi) * oint dl / (R |grad psi|).

    ``f_of_xn`` may be a callable or a (xn_tab, f_tab) pair, or an array tabulated
    on the same uniform abscissa as the profiles.  The first draft called it as
    ``f_of_xn(s)`` unconditionally and blew up on an array.
    """
    if levels is None:
        levels = np.linspace(0.05, 0.95, n_psi)
    if callable(f_of_xn):
        fget = f_of_xn
    elif isinstance(f_of_xn, (tuple, list)) and len(f_of_xn) == 2:
        fget = lambda s: float(np.interp(s, f_of_xn[0], f_of_xn[1]))
    else:
        arr = np.asarray(f_of_xn, dtype=float)
        fget = lambda s: float(np.interp(s, np.linspace(0.0, 1.0, arr.size), arr))

    dpsi = psi_bnd - psi_ax
    grad = dom.nodal_gradient(psi)
    fld = dom.p1_field(psi)

    out_x, out_q = [], []
    for s in levels:
        p = trace_contour(dom, psi, psi_ax + s * dpsi, fld=fld)
        if p is None:
            continue
        if not np.allclose(p[0], p[-1]):
            p = np.vstack([p, p[:1]])
        tr = p[1:, 0] - p[:-1, 0]
        tz = p[1:, 1] - p[:-1, 1]
        dl = np.sqrt(tr ** 2 + tz ** 2)
        mid = np.column_stack([0.5 * (p[:-1, 0] + p[1:, 0]),
                               0.5 * (p[:-1, 1] + p[1:, 1])])
        gR = dom.sample(grad[:, 0], mid)
        gZ = dom.sample(grad[:, 1], mid)
        val = float(np.sum(dl / np.maximum(mid[:, 0] * np.hypot(gR, gZ), 1e-300)))
        out_x.append(float(s))
        out_q.append(float(fget(s) / (2.0 * np.pi) * val))
    return np.array(out_x), np.array(out_q)
