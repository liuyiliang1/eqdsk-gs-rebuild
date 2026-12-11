# -*- coding: utf-8 -*-
"""rebuild.py - end-to-end: target profile table -> a JOREK-ready equilibrium set.

WHAT IT PRODUCES
    <outdir>/eqdsk_new.dat          the Grad-Shafranov solution, same 129x129 grid
    <outdir>/jorek_density          rho(psi_N)   for n_ext points
    <outdir>/jorek_temperature      T(psi_N)     for the SAME points
    <outdir>/jorek_ffprime          FF'(psi_N)   for the SAME points
    <outdir>/rebuild_report.md      every number and every check
    <outdir>/rebuild.json           the machine-readable version of the above

THE CHAIN, AND WHY EACH LINK EXISTS
    1. reference g-file  -> LCFS contour  = the GS domain (the wiki's
       "psi-contour around the plasma").  A rectangle is wrong: step2-regions
       measured 67% of rectangular nodes outside the LCFS, carrying real GS
       sources, which cannot be matched by any (p, F) pair.
    2. target package    -> p(psi_N) -> p'(psi_N) on the SAME abscissa.
    3. solve             Delta*psi = mu0 R p' + FF'/R, psi = psi_bnd on the
       contour, under-relaxed Picard alpha = 0.8, Delta_psi fixed (it is an
       INPUT in JOREK: equilibrium.f90:215-221 overwrites delta_psi_GS from
       psi_bnd - psi_axis; the plasma current is the OUTPUT).
    4. map back           annotate the FEM field onto the original regular
       (R, Z) grid.  Outside the LCFS the reference psi is affinely rescaled so
       the topology (X point, limiter) is preserved bit for bit while only the
       value scale changes -- building a vacuum solution there is not needed
       because JOREK only reads the field for its flux labels and geometry.
    5. profiles          rho and T from the target package; FF' from the solve.

FF' AND THE PLASMA CURRENT
    FF' is the one profile the user did NOT provide, so it is the one freedom
    left.  It is taken from the reference g-file in SHAPE and rescaled by k so
    that the resulting Ip lands on the reference value.  Only the FF' half of
    Ip responds to k (measured split: p' part +2.42 MA, FF' part +0.58 MA for
    the reference case), so the rescale is
        k = (Ip_target - Ip_p) / Ip_f
    iterated twice because the psi map shifts slightly.  The naive
    Ip_target/Ip is wrong by a factor of two here.

    If the required k is NEGATIVE the target pressure support cannot be carried
    at that current with a positive FF', and the code says so instead of
    silently shipping a reversed field.  Run with --current auto to accept
    whatever Ip the target profiles produce.
"""
from __future__ import print_function

import argparse
import json
import os
import sys

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator, RectBivariateSpline

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from . import gfile_io as io
from . import contour as CT
from . import gs_engine as E
from . import free_boundary as FB
from . import bootstrap as BSD
from .const import MU0, E_CHARGE

N_EXT = 193          # fallback only; the real value is derived from the g-file
# psi_max default is DERIVED from the g-file, not hard-coded: eqdsk2jorek.f90's
# SOL extension is 0.4 beyond the LCFS for the EHL case, but that is a property
# of the reference equilibrium's own generator, not of Grad-Shafranov.  A
# different device with a different SOL width must not inherit 1.4.
PSI_MAX = 1.4        # fallback only
N_SOL = 64           # fallback only


def _is_float(txt):
    try:
        float(str(txt).strip())
        return True
    except (TypeError, ValueError):
        return False


def _read_xlsx_rows(path):
    """Read the first worksheet of an ``.xlsx`` with no third-party dependency.

    An ``.xlsx`` is a zip archive: the cell text lives in
    ``xl/worksheets/sheet1.xml`` and the strings in ``xl/sharedStrings.xml``,
    both plain XML.  Returns a dense list of rows of strings (missing cells
    become ``""``), which is exactly what the CSV reader produces.
    """
    import zipfile
    from xml.etree import ElementTree as ET

    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    with zipfile.ZipFile(path) as zf:
        names = zf.namelist()
        shared = []
        if "xl/sharedStrings.xml" in names:
            root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in root.iter(ns + "si"):
                shared.append("".join(t.text or "" for t in si.iter(ns + "t")))
        sheet = "xl/worksheets/sheet1.xml"
        if sheet not in names:
            cand = sorted(n for n in names if n.startswith("xl/worksheets/sheet"))
            if not cand:
                raise ValueError("%s: no worksheet inside the archive" % path)
            sheet = cand[0]
        root = ET.fromstring(zf.read(sheet))

    grid = {}
    for row in root.iter(ns + "row"):
        idx = int(row.get("r", 0) or 0)
        cells = {}
        for cell in row.iter(ns + "c"):
            ref = cell.get("r", "")
            col = "".join(ch for ch in ref if ch.isalpha())
            if not col:
                continue
            n = 0
            for ch in col:
                n = n * 26 + (ord(ch.upper()) - 64)
            kind = cell.get("t")
            v = cell.find(ns + "v")
            if kind == "s" and v is not None:
                val = shared[int(v.text)]
            elif kind == "inlineStr":
                val = "".join(t.text or "" for t in cell.iter(ns + "t"))
            elif v is not None:
                val = v.text or ""
            else:
                val = ""
            cells[n - 1] = val
        if cells:
            grid[idx] = cells
    if not grid:
        raise ValueError("%s: the worksheet has no cells" % path)
    rows = []
    for idx in range(1, max(grid) + 1):
        cells = grid.get(idx, {})
        rows.append([cells.get(i, "") for i in range((max(cells) + 1) if cells else 0)])
    return rows


def _target_rows(path):
    """``.xlsx`` or CSV target file -> list of raw comma-joined rows."""
    if str(path).lower().endswith(".xlsx"):
        return [",".join(r) for r in _read_xlsx_rows(path)]
    with open(path, "r", encoding="utf-8-sig") as fh:
        return [ln.strip() for ln in fh if ln.strip()]


def load_target(csv_path):
    """Target package -> (psi_N, ne[m-3], Te[keV], Ti[keV], p[Pa]).

    Accepts both the 7-column package CSV (``psi_N,R_cm,ne_m3,Te_keV,Ti_keV,...``
    with optional ``#`` metadata line) and 8-column exports
    (``psi,R(cm),ne,ne(m-3),Te(keV),Ti(keV),pressure(kPa),...``).
    """
    hdr, raw = _target_table(csv_path)

    if hdr is not None:
        c_psi = _col_of(hdr, ("psi_n", "psi"), 0)
        c_ne = _col_of(hdr, ("ne_m3", "ne(m-3)", "ne_m-3"), 2)
        c_te = _col_of(hdr, ("te_kev", "te(kev)"), 3)
        c_ti = _col_of(hdr, ("ti_kev", "ti(kev)"), 4)
    else:
        c_psi, c_ne, c_te, c_ti = 0, 2, 3, 4

    psn = raw[:, c_psi]
    ne = raw[:, c_ne]
    te = raw[:, c_te]
    ti = raw[:, c_ti]
    p = ne * (te + ti) * 1e3 * E_CHARGE
    return psn, ne, te, ti, p


def _target_table(path):
    """Target package -> (header names or None, numeric rows).

    Accepts the 7-column package CSV (``psi_N,R_cm,ne_m3,Te_keV,Ti_keV,...``),
    8-column exports (``psi,R(cm),ne,ne(m-3),Te(keV),Ti(keV),pressure(kPa),...``)
    and -- without any third-party dependency -- the ``.xlsx`` workbook those
    CSVs were exported from.  Leading title rows are skipped and the header row
    is located rather than assumed to be the first line.
    """
    lines = [ln for ln in (r.strip() for r in _target_rows(path))
             if ln and not ln.lstrip().startswith("#")]
    if len(lines) < 2:
        raise ValueError("target csv %s: too few data rows" % path)

    first = None
    for i, ln in enumerate(lines):
        parts = [p.strip() for p in ln.split(",") if p.strip()]
        if sum(1 for p in parts if _is_float(p)) >= 3:
            first = i
            break
    if first is None:
        raise ValueError("target csv %s: no numeric rows found" % path)

    hdr_row = None
    for j in range(first - 1, -1, -1):
        parts = [p.strip() for p in lines[j].split(",") if p.strip()]
        if sum(1 for p in parts if not _is_float(p)) >= 3:
            hdr_row = j
            break

    hdr = ([c.strip().lower() for c in lines[hdr_row].split(",")]
           if hdr_row is not None else None)
    rows = []
    for ln in lines[first:]:
        parts = [x.strip() for x in ln.split(",") if x.strip() != ""]
        if len(parts) >= 5 and all(_is_float(x) for x in parts):
            rows.append([float(x) for x in parts])
    raw = np.asarray(rows, dtype=float)
    if raw.ndim != 2 or raw.shape[1] < 5:
        raise ValueError("target csv %s: expected >=5 numeric columns" % path)
    return hdr, raw


def _col_of(hdr, candidates, fallback, names_only=False):
    """Column index of the first header matching one of ``candidates``."""
    if hdr is None:
        return fallback
    for pat in candidates:
        for i, h in enumerate(hdr):
            if h == pat:
                return i
    if names_only:
        return None
    for pat in candidates:
        if len(pat) < 3:
            continue
        for i, h in enumerate(hdr):
            if pat in h:
                return i
    return fallback


JSHAPE_NAMES = ("j_tor", "j_tor(a/m2)", "currdens", "j(a/m2)", "j_a_m2",
                "j_parallel", "鐢垫祦瀵嗗害", "j")


def load_target_jshape(*paths):
    """Toroidal-current column of a target package, or ``(None, None)``.

    Looks for a current-density column by name (``j_tor`` / ``currdens`` /
    ``j(A/m2)`` / ...) and returns ``(psi_N, j)`` in the file's own unit --
    the Excel export carries MA/m^2 in an unnamed eighth column.  Only the
    *shape* is used downstream (the invert normalises by ``|j(0)|`` and fixes
    the amplitude from ``Ip``), so the unit cancels.  A package without such a
    column -- the 7-column ``examples/ehl_ti15te_ne11e19.csv``, for instance --
    is not an error: the caller picks the fallback and records it.
    """
    for path in paths:
        if not path:
            continue
        hdr, raw = _target_table(path)
        if hdr is None:
            continue
        c_j = _col_of(hdr, JSHAPE_NAMES, None)
        if c_j is None and raw.shape[1] > len(hdr):
            # a workbook exported from the Excel sheet carries the current
            # density as an UNNAMED eighth column, one past the seven names
            c_j = len(hdr)
        if c_j is None or c_j >= raw.shape[1]:
            continue
        c_psi = _col_of(hdr, ("psi_n", "psi"), 0)
        return raw[:, c_psi], raw[:, c_j]
    return None, None



def load_ffprime_file(path, xn_tab):
    """Load an FF'(psi_N) profile (per psi_N) from ``.npz`` or 2-column text."""
    if path.lower().endswith(".npz"):
        d = np.load(path)
        xn_src = np.asarray(d["xn"], dtype=float)
        ffp_src = np.asarray(d["ffp"], dtype=float)
    else:
        arr = np.loadtxt(path, comments="#")
        if arr.ndim != 2 or arr.shape[1] < 2:
            raise ValueError("ffprime file %s: expected 2 columns (psi_N, FF')" % path)
        xn_src, ffp_src = arr[:, 0], arr[:, 1]
    return PchipInterpolator(xn_src, ffp_src, extrapolate=True)(xn_tab)


def _parse_floor(txt, default=None):
    """Parse a CLI floor/width that accepts 'none' as an explicit opt-out."""
    if txt is None:
        return default
    s = str(txt).strip().lower()
    if s in ("none", "off", "-", ""):
        return None
    v = float(s)
    return None if v <= 0.0 else v


def extend_sol_c1(psi_core, y_core, psi_sol, y_floor, L_decay=None):
    """Extend a core profile beyond psi_N = 1 with an exactly C1, monotone tail.

    Replaces the historical ``np.interp`` clamp, which held the profile flat at
    its separatrix value all the way through the SOL.  On the EHL case that
    pinned ``jorek_density`` at 0.1349256 and ``jorek_temperature`` at
    5.802508e-4 (30.0 eV) where the reference case has 5.17 eV, and because
    namelist ``eta_T_dependent = .t.`` the 30 eV plateau made the SOL
    resistivity (30/5.17)^1.5 = 13.98 times too low.

    The same clamp is also what produced the C0 kink at psi_N = 1: JOREK's own
    ``derivProf`` (datatypes/profiles.f90:221) measured max|d2 rho/d psi2| =
    1381 at psi_N = 1.0000 on the v5 files, against 834 on the reference.

    Construction
    ------------
    With ``D = y0 - floor`` and ``g0 = -y'(1-)`` taken from the ANALYTIC
    derivative of a cubic spline through the core samples:

    * ``g0 > 0``: natural length ``L0 = D/g0``.  If ``L_decay`` is None, has
      ``L_decay >= L0``, or ``1/L_decay - g0/D <= 0``, use the pure exponential
      ``floor + D*exp(-s/L0)``.
    * ``L_decay < L0``: ``c = 1/L_decay - g0/D > 0`` and
      ``floor + D*(1 + c*s)*exp(-s/L_decay)``.  Its derivative is
      ``-(g0 + D*c*s/L_decay)*exp(-s/L_decay) <= 0``, so it stays monotone and
      never dips below the floor while decaying faster than the natural form.
    * ``g0 <= 0`` (core already flat at psi = 1): ``y'(1-) = 0``, and assigning
      a synthetic g0 would CREATE a new kink.  Instead take the decay length
      as ``L_decay`` (or 0.03) and use the damped branch, whose derivative at
      ``s = 0`` is exactly zero, so C1 still holds.

    Measured on the EHL target: density L0 = 0.036887 (g0 = 3.386673,
    D = 0.1349256 - 0.01), giving 0.09902 / 0.07343 / 0.05520 / 0.04221 at
    psi_N = 1.0125 / 1.025 / 1.0375 / 1.05, against reference 0.10838 /
    0.07853 / 0.05506 / 0.03787.
    """
    psi_core = np.asarray(psi_core, dtype=float)
    y_core = np.asarray(y_core, dtype=float)
    psi_sol = np.asarray(psi_sol, dtype=float)
    y0 = float(y_core[-1])
    if y_floor is None or float(y_floor) >= y0:
        return np.full_like(psi_sol, y0)      # backward-compatible flat clamp
    floor = float(y_floor)
    D = y0 - floor
    s = psi_sol - 1.0

    cs = CubicSpline(psi_core, y_core)
    g0 = max(-float(cs.derivative()(1.0)), 0.0)

    if g0 <= 0.0:
        # Core is already flat at psi_N = 1 -> a synthetic g0 would reintroduce
        # the very kink this function exists to remove.
        L = float(L_decay) if (L_decay is not None and float(L_decay) > 0.0) else 0.03
        return floor + D * (1.0 + s / L) * np.exp(-s / L)

    L0 = D / g0
    if L_decay is None or float(L_decay) >= L0:
        return floor + D * np.exp(-s / L0)
    L = float(L_decay)
    c = 1.0 / L - g0 / D
    if c <= 0.0:
        return floor + D * np.exp(-s / L0)
    return floor + D * (1.0 + c * s) * np.exp(-s / L)


def smooth_ffprime_axis(xn, ffp, psi_cut=0.06):
    """Remove grid-quantisation jumps in FF'(psi_N) near the magnetic axis.

    Near psi_N = 0, regular-grid bin statistics (<R>, <1/R>) only sample 1-2
    pixels, so backed-out FF' profiles (e.g. from jshape inversion) often show
    a sharp outlier at i = 0 (psi_N = 0) and small cell jitter on [0, psi_cut].
    This fits a Huber-reweighted quadratic over [x_lo, x_hi] (skipping the
    noisy axis cells) and blends FF' smoothly into the fit on [0, psi_cut]
    using a C^2 quintic Hermite transition, leaving psi_N >= psi_cut exact.
    """
    xn = np.asarray(xn, dtype=float)
    ffp = np.asarray(ffp, dtype=float).copy()
    psi_cut = float(psi_cut)
    if psi_cut <= 0.0 or xn.size < 16:
        return ffp

    x_lo = max(0.015, float(xn[2]))
    x_hi = min(0.30, max(0.14, 2.2 * psi_cut))
    m = (xn >= x_lo) & (xn <= x_hi)
    if int(m.sum()) < 6:
        return ffp

    xf, yf = xn[m], ffp[m]
    w = np.ones_like(xf)
    A = np.column_stack([np.ones_like(xf), xf, xf ** 2])
    c = None
    for _ in range(6):
        c, *_ = np.linalg.lstsq(A * w[:, None], yf * w, rcond=None)
        r = np.abs(yf - A @ c)
        mad = float(np.median(r)) + 1e-12
        w = np.minimum(1.0, 1.5 * mad / (r + 1e-12))

    y_poly = c[0] + c[1] * xn + c[2] * (xn ** 2)
    t = np.clip(xn / psi_cut, 0.0, 1.0)
    b = (t ** 3) * (10.0 - 15.0 * t + 6.0 * (t ** 2))
    return (1.0 - b) * y_poly + b * ffp


def build_tables(psn, ne, te, ti, p, xn_tab):
    """Interpolate the package onto the solver abscissa, then differentiate there.

    Interpolate FIRST and differentiate SECOND on the same 193-point abscissa.
    Differentiating the raw 201-point table and interpolating the derivative
    afterwards mixes two discretisations and, where the H-drive profile turns
    over sharply at psi_N ~ 0.96, the two disagree visibly.
    """
    p_tab = PchipInterpolator(psn, p, extrapolate=True)(xn_tab)
    ne_tab = PchipInterpolator(psn, ne, extrapolate=True)(xn_tab)
    te_tab = PchipInterpolator(psn, te, extrapolate=True)(xn_tab)
    ti_tab = PchipInterpolator(psn, ti, extrapolate=True)(xn_tab)
    pprime = CubicSpline(xn_tab, p_tab, bc_type="not-a-knot").derivative()(xn_tab)
    return p_tab, ne_tab, te_tab, ti_tab, pprime


def ramp_to_psi_max(xn_tab, arr, psi_max=PSI_MAX, n_ext=N_EXT):
    """Extend a psi_N domain profile from [0,1] to [0, psi_max] with a linear ramp.

    JOREK reads n_ext points spanning psi_N 0 .. psi_max.  Beyond the LCFS the
    profile values must decay smoothly to the wall; a linear ramp from the edge
    value down to the same value (i.e. a constant) is the honest default: it
    does not invent a SOL source and it keeps the file monotone.
    """
    psi_file = np.arange(n_ext) * (psi_max / (n_ext - 1))
    if arr.size != n_ext:
        # solver table is on [0,1]; extend by holding the edge value
        src = np.linspace(0.0, 1.0, arr.size)
        out = np.interp(np.minimum(psi_file, 1.0), src, arr)
        return psi_file, out
    return psi_file, arr


def psi_on_regular_grid(dom, psi, R, Z, gref, psi_ax_old, psi_bnd_old,
                        psi_ax_new, psi_bnd_new, snap=0.0, ip_scale=None):
    """Annotate the FEM solution onto the regular (R, Z) grid.

    Inside the LCFS the FEM solution is sampled with its own P1 interpolant
    (exact for the discrete solution -- nearest-node sampling here would
    quantise the field and corrupt the X-point search downstream).

    Outside the LCFS:
      - ``ip_scale is None`` (legacy ``affine``): rescale reference psi by
        ``dpsi_new / dpsi_old``.
      - ``ip_scale is not None`` (``ip-affine``): rescale outside LCFS by
        ``ip_scale = Ip_new / Ip_ref``, which preserves continuity at the LCFS
        and satisfies Ampere's law across the LCFS (zero net surface current).
    """
    fld = dom.p1_field(psi)
    RR, ZZ = np.meshgrid(R, Z)                    # [Z, R] to match psirz
    pts_r = RR.ravel()
    pts_z = ZZ.ravel()
    inside = _which_inside(poly_dom=dom.poly, pts=(pts_r, pts_z))
    ref_n = E.bilinear(R, Z, gref, pts_r, pts_z)
    if ip_scale is None:
        mapped = psi_ax_new + ref_n * (psi_bnd_new - psi_ax_new)
    else:
        mapped = psi_bnd_new + float(ip_scale) * (ref_n - 1.0) * (psi_bnd_old - psi_ax_old)
    out = np.empty(pts_r.size)
    if inside.any():
        out[inside] = fld(pts_r[inside], pts_z[inside])
    if (~inside).any():
        out[~inside] = mapped[~inside]
    if snap > 0.0 and inside.any():
        d = _dist_to_poly(dom.poly, pts_r[inside], pts_z[inside])
        w = np.clip(1.0 - d / snap, 0.0, 1.0)
        w = w * w * (3.0 - 2.0 * w)
        out[inside] = (1.0 - w) * out[inside] + w * mapped[inside]
    return out.reshape(RR.shape)


def _dist_to_poly(poly, pr, pz):
    """Distance from each point to the closed polygon ``poly`` (n, 2)."""
    poly = np.asarray(poly, dtype=float)
    a = poly
    b = np.roll(poly, -1, axis=0)
    d2 = np.full(pr.size, np.inf)
    for i in range(a.shape[0]):
        ax, ay = a[i]
        dx = b[i, 0] - ax
        dy = b[i, 1] - ay
        t = np.clip(((pr - ax) * dx + (pz - ay) * dy) / (dx * dx + dy * dy), 0.0, 1.0)
        qx = ax + t * dx
        qy = ay + t * dy
        d2 = np.minimum(d2, (pr - qx) ** 2 + (pz - qy) ** 2)
    return np.sqrt(d2)


def _which_inside(poly_dom, pts):
    """Point-in-polygon by cross products (vectorised, no matplotlib path)."""
    pr, pz = pts
    poly = np.asarray(poly_dom, dtype=float)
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


def _surface_stats(R, Z, psi_grid, psi_ax, psi_bnd, n_bins, ax_r=None, ax_z=None):
    """Flux-surface averages and shell areas by CLOSED-CONTOUR integration.

    Replaces the original pixel-binning version, which folded the private-flux
    region and the divertor legs into psi_N in [0, 1]: measured on the EHL
    reference g-file the binned ``inside`` mask covered 3.906841 m^2 against a
    true LCFS enclosed area of 2.606975 m^2 (50% over), and the resulting
    <R> had an RMS wiggle of 66.999 mm where the contour formulation gives
    0.119 mm.

    For each level psi_N = k / (n_bins - 1) this integrates along the closed
    contour that surrounds the magnetic axis:

        W   = integral dl / |grad psi_N|              (= dA/dpsi_N, no 2*pi*R)
        <R> = integral R dl / |grad psi_N| / W
        <1/R> = integral (1/R) dl / |grad psi_N| / W

    The returned ``a`` already carries the trapezoidal quadrature weight of
    the sampling grid: inner points get ``h``, both end points get ``h/2``,
    so that ``a.sum()`` equals the enclosed LCFS area to 0.12% (measured
    2.603941 vs 2.606975 m^2).  Boxcar weights overshoot by 1.79% because the
    last shell's W is 27% higher than the second-to-last (the X point is
    approached), so a full-width bin there double-counts.

    Parameters
    ----------
    ax_r, ax_z : float or None
        Magnetic-axis position.  ``ax_z`` defaults to ``Z[argmin psi_grid]``;
        it is only used by the analytic k=0 limit, where the Hessian of psi_N
        is evaluated at the axis (wrong if a single-null equilibrium has its
        axis off Z=0 and one assumes Z=0).
    """
    R = np.asarray(R, dtype=float)
    Z = np.asarray(Z, dtype=float)
    xnG = (psi_grid - psi_ax) / (psi_bnd - psi_ax)
    h = 1.0 / float(n_bins - 1)

    # Cubic tensor spline over (Z, R): analytic first derivatives everywhere
    # and second derivatives at the axis for the k=0 Hessian limit.  A plain
    # bilinear gradient is nearly as good mid-radius (|d<R>| ~ 0.0035 mm for
    # both) but is only C^0 in the gradient, which matters near the X point.
    # NOTE: RectBivariateSpline(Z, R, xnG) puts Z first, so dx is d/dZ and
    # dy is d/dR.
    spl = RectBivariateSpline(Z, R, xnG, kx=3, ky=3, s=0)

    def grad_norm(pr, pz):
        # grid=False: evaluate at scattered (R, Z) contour points, not on a
        # tensor-product mesh.  With the default grid=True the spline demands
        # strictly increasing inputs and raises ValueError.
        dr = spl(pz, pr, dx=0, dy=1, grid=False).ravel()
        dz = spl(pz, pr, dx=1, dy=0, grid=False).ravel()
        return np.hypot(dr, dz)

    Ravg = np.full(n_bins, np.nan)
    Rin = np.full(n_bins, np.nan)
    Wtab = np.zeros(n_bins)

    # ---- k = 0: analytic limit at the magnetic axis ------------------------
    if ax_r is not None and float(ax_r) > 0.0:
        r_ax = float(ax_r)
        if ax_z is None:
            idx = np.unravel_index(np.argmin(xnG), xnG.shape)
            z_ax = float(Z[idx[0]])
        else:
            z_ax = float(ax_z)
        dr2 = spl(z_ax, r_ax, dx=0, dy=2).ravel()[0]   # d2/dR2
        dz2 = spl(z_ax, r_ax, dx=2, dy=0).ravel()[0]   # d2/dZ2
        drz = spl(z_ax, r_ax, dx=1, dy=1).ravel()[0]   # d2/dRdZ
        det = abs(dr2 * dz2 - drz * drz)
        if det > 0.0:
            Wtab[0] = 2.0 * np.pi / np.sqrt(det)
        Ravg[0] = r_ax
        Rin[0] = 1.0 / r_ax

    # ---- k = 1 .. n_bins-2: closed rings around the axis --------------------
    bad_levels = []
    for k in range(1, n_bins - 1):
        lev = psi_ax + k * h * (psi_bnd - psi_ax)
        poly = CT.contour_path(R, Z, psi_grid, lev)
        if poly is None or poly.shape[0] < 4:
            bad_levels.append(k)
            continue
        # drop the repeated closing vertex, then integrate as an open chain
        pts = poly[:-1] if np.allclose(poly[0], poly[-1]) else poly
        pr, pz = pts[:, 0], pts[:, 1]
        # trapezoid pairing: midpoint gradient of each segment
        seg_r = 0.5 * (pr + np.roll(pr, -1))
        seg_z = 0.5 * (pz + np.roll(pz, -1))
        dl = np.hypot(np.roll(pr, -1) - pr, np.roll(pz, -1) - pz)
        g = np.maximum(grad_norm(seg_r, seg_z), 1.0e-10)
        w = dl / g                        # dA/dpsi_N carried by each segment
        Wk = float(w.sum())
        if Wk <= 0.0:
            bad_levels.append(k)
            continue
        Wtab[k] = Wk
        Ravg[k] = float(np.sum(0.5 * (pr + np.roll(pr, -1)) * w) / Wk)
        Rin[k] = float(np.sum(0.5 * (1.0 / pr + 1.0 / np.roll(pr, -1)) * w) / Wk)

    # ---- k = n_bins-1: the separatrix itself -------------------------------
    # lv -> 1 is singular (|grad| -> 0 at the X point, so W diverges).  Take the
    # highest level that still closes around the axis; measured <R> moves
    # 0.885132 -> 0.871479 -> 0.858220 m for lv = 0.995 -> 0.998 -> 0.9995,
    # i.e. 41 mm over that range, so the choice is a half-shell average.
    lv_cap = min(0.998, 1.0 - 0.25 * h)
    lv_try = [lv_cap, min(0.996, lv_cap), min(0.993, lv_cap)]
    for lv in lv_try:
        lev = psi_ax + lv * (psi_bnd - psi_ax)
        poly = CT.contour_path(R, Z, psi_grid, lev)
        if poly is None or poly.shape[0] < 4:
            continue
        pts = poly[:-1] if np.allclose(poly[0], poly[-1]) else poly
        pr, pz = pts[:, 0], pts[:, 1]
        seg_r = 0.5 * (pr + np.roll(pr, -1))
        seg_z = 0.5 * (pz + np.roll(pz, -1))
        dl = np.hypot(np.roll(pr, -1) - pr, np.roll(pz, -1) - pz)
        g = np.maximum(grad_norm(seg_r, seg_z), 1.0e-10)
        w = dl / g
        Wk = float(w.sum())
        if Wk <= 0.0:
            continue
        Wtab[-1] = Wk
        Ravg[-1] = float(np.sum(seg_r * w) / Wk)
        Rin[-1] = float(np.sum(0.5 * (1.0 / pr + 1.0 / np.roll(pr, -1)) * w) / Wk)
        break

    # ---- fill any failed level by interpolation ----------------------------
    if bad_levels or np.any(~np.isfinite(Ravg)):
        idx = np.arange(n_bins, dtype=float)
        ok = np.isfinite(Ravg) & np.isfinite(Rin)
        if ok.sum() == 0:
            raise RuntimeError("_surface_stats: no level produced a closed contour")
        if np.any(~ok):
            Ravg = np.interp(idx, idx[ok], Ravg[ok])
            Rin = np.interp(idx, idx[ok], Rin[ok])
    if np.any(Wtab <= 0.0):
        raise RuntimeError("_surface_stats: shell widths not finite")

    # trapezoidal quadrature: inner points h, both ends h/2
    weights = np.full(n_bins, h)
    weights[0] = 0.5 * h
    weights[-1] = 0.5 * h
    a = Wtab * weights                   # polar shell area, m^2
    if not np.isfinite(a).all() or a.sum() <= 0.0:
        raise RuntimeError("_surface_stats: non-positive total shell area")
    return Ravg, Rin, a


def bootstrap_jshape(xn_tab, grid, psi_ax, psi_bnd, R, Z, F_of_xn, pprime, dpsi,
                     ne_si, te_eV, ti_eV, ip_target_ma, zeff=1.0, bs_scale=1.0,
                     ohmic_model="spitzer", tite_mode="equal", variant="standard",
                     psin_cutoff=1.0, R_ax=None):
    """``<j>(psi_N)`` of the current iterate: Sauter ``j_bs`` plus ohmic ``j_oh``.

    In steady state the loop voltage is constant on a flux surface and
    ``j_oh = E / eta`` with Spitzer resistivity, so ``j_oh`` scales like
    ``T_e^{3/2}``: its SHAPE is fixed by the temperature profile and only its
    amplitude ``c_oh`` is free.  ``c_oh`` is set so that the total carries the
    requested ``Ip``, which is also what fixes the bootstrap fraction
    ``f_bs = I_bs / Ip``.

    ``tite_mode`` decides which temperatures drive the fits: ``equal`` uses the
    single-fluid ``T = (T_e + T_i)/2`` on both sides (this is what a JOREK run
    with ``with_TiTe = .false.`` can actually represent), ``table`` uses the
    table's own ``T_e`` and ``T_i``.
    """
    xn = np.asarray(xn_tab, dtype=float)
    dpsi = float(dpsi)
    geo = BSD.flux_surface_metrics(xn, R, Z, grid, float(psi_ax), float(psi_bnd),
                                   F_of_xn, q_of_xn=None, R_ax=R_ax)

    te = np.asarray(te_eV, dtype=float)
    ti = np.asarray(ti_eV, dtype=float)
    if str(tite_mode) == "equal":
        t_eq = 0.5 * (te + ti)
        te_fit, ti_fit = t_eq, t_eq
    else:
        te_fit, ti_fit = te, ti

    # ``sauter_bootstrap`` divides by the JOULE temperatures, so the gradients
    # have to be joule-per-flux as well (rung 10 pins that convention against
    # JOREK's compiled Fortran).  ``pprime`` carries dP/dpsi_N; the Sauter fits
    # want the PHYSICAL derivative dP/dpsi = pprime / dpsi.
    d_te = np.gradient(te_fit, xn) / dpsi * E_CHARGE
    d_ti = np.gradient(ti_fit, xn) / dpsi * E_CHARGE
    # ``pprime`` carries dP/dpsi_N; the Sauter fits want the PHYSICAL derivative
    # dP/dpsi, which is pprime / dpsi.
    d_p = np.asarray(pprime, dtype=float) / dpsi
    geom = dict(F=np.asarray(F_of_xn, dtype=float), B_avg=geo["B_avg"],
                B2_avg=geo["B2_avg"], invR_A=geo["invR_A"],
                R0_geom=geo["R0_geom"], q=geo["q"], ft=geo["ft"],
                eps=geo["eps"], dA_dpsi=geo["dA_dpsi"])
    bs = BSD.sauter_bootstrap(xn, dpsi, d_p, d_te, d_ti,
                              np.asarray(ne_si, dtype=float),
                              te_fit, ti_fit, geom, zeff=float(zeff))

    j_bs = np.asarray(bs["j_tor"], dtype=float) * float(bs_scale)
    if float(psin_cutoff) < 1.0:
        j_bs = j_bs * 0.5 * (1.0 - np.tanh((xn - float(psin_cutoff)) / 0.02))

    d_a = np.asarray(geo["dA_dpsi"], dtype=float) * dpsi      # m^2 per unit psi_N
    ip_of = lambda j: float(np.trapezoid(np.asarray(j, dtype=float) * d_a, xn))
    i_bs = ip_of(j_bs)

    if str(ohmic_model) == "flat":
        j_oh = np.ones_like(xn)
    else:                                                     # "spitzer"
        # The same loop voltage drives j_oh proportional to the NEOCLASSICAL
        # conductivity x F x <1/R^2>_V (Sauter 1999 Eq. 18), not to the bare
        # T_e^{3/2}.  Across a diverted edge the trapped fraction peaks near
        # mid-radius, so sigma_neo falls to ~0.3-0.45 of Spitzer there and the
        # ohmic current has to pile up closer to the axis; the bare T_e^{3/2}
        # shape spreads it too wide and leaves the axis under-fed (q0 ~1.34
        # instead of ~1.07 for the same total current).
        sigma = BSD.sauter_sigma_neo(xn, np.asarray(ne_si, dtype=float),
                                     te_fit, geo, zeff=float(zeff))
        # sigma * F * <1/R^2>_V is a PARALLEL current <j.B>, not the toroidal
        # <j_phi>.  The exact identity is
        #     <j_phi> = k * <j.B> + j_PS,   k = F <1/R>_A / <B^2>_V
        # so the projection factor k has to be applied here (it falls ~26% from
        # axis to edge on a diverted surface, i.e. it is not a constant absorbed
        # by c_oh: leaving it out over-fills the edge and under-feeds the axis).
        k_proj = (geom["F"] * geo["invR_A"] / geo["B2_avg"]).astype(float)
        j_oh = (np.asarray(sigma, dtype=float) * geom["F"]
                * geo["invR2_V"]) * k_proj
        peak_oh = float(np.max(np.abs(j_oh)))
        if peak_oh > 0.0:
            j_oh = j_oh / peak_oh
    i_oh = ip_of(j_oh)

    # Pfirsch-Schlueter term of the SAME identity.  <j_phi> = k<j.B> + j_PS, so
    # a target toroidal current that omits j_PS asks the equilibrium for a
    # parallel current that is short by j_PS/k.  It is +0.1059 MA here, i.e.
    # 3.5% of the plasma current -- large enough to move q0, so it belongs in
    # the target (the earlier "double counting" verdict was confounded: j_oh
    # was missing k_proj at the time, and the two errors partially cancelled).
    j_ps = ((geom["F"] ** 2) * geo["invR_A"] / geo["B2_avg"] - geo["R_A"]) * d_p
    i_ps = ip_of(j_ps)

    need = float(ip_target_ma) * 1e6 - i_bs - i_ps
    c_oh = need / i_oh if abs(i_oh) > 1e-30 else 0.0
    j_tot = j_ps + j_bs + c_oh * j_oh

    # True midplane toroidal current on the HFS / LFS crossings of each surface,
    # from the same identity the inversion uses:
    #   <j> = -<R> p' - FF' <1/R> / mu0  =>  j(R) = -R p' + (<j>+<R>p')/(<1/R> R)
    # At the axis this collapses to <j> exactly.  The old ``j_in_min_core`` was
    # the minimum of <j> over the first 60% of psi_N -- not the midplane.
    invR_A = np.asarray(geo["invR_A"], dtype=float)
    R_A = np.asarray(geo["R_A"], dtype=float)
    r_in = np.asarray(geo["R_in"], dtype=float)
    r_out = np.asarray(geo["R_out"], dtype=float)
    inv_safe = np.where(np.abs(invR_A) > 1e-30, invR_A, np.nan)
    j_mid_in = -r_in * d_p + (j_tot + R_A * d_p) / (inv_safe * r_in)
    j_mid_out = -r_out * d_p + (j_tot + R_A * d_p) / (inv_safe * r_out)

    peak = int(np.argmax(np.abs(j_bs)))
    info = dict(
        I_bs_MA=float(i_bs / 1e6), I_oh_MA=float(c_oh * i_oh / 1e6),
        I_ps_MA=float(i_ps / 1e6),
        f_bs=float(i_bs / (float(ip_target_ma) * 1e6)) if ip_target_ma else 0.0,
        c_oh=float(c_oh), zeff=float(zeff), bs_scale=float(bs_scale),
        bs_variant=str(variant), ohmic_model=str(ohmic_model),
        tite_mode=str(tite_mode),
        j_bs_peak_MA_m2=float(np.abs(j_bs).max() / 1e6),
        j_bs_peak_psi_n=float(xn[peak]),
        j_axis_MA_m2=float(j_tot[0] / 1e6),
        j_mid_in_MA_m2=float(np.nanmax(j_mid_in) / 1e6),
        j_mid_out_MA_m2=float(np.nanmax(j_mid_out) / 1e6),
        j_mid_in_min_MA_m2=float(np.nanmin(j_mid_in) / 1e6),
        j_bulk_min_core_MA_m2=float(j_tot[: max(3, int(0.6 * xn.size))].min() / 1e6),
        j_bulk_max_edge_MA_m2=float(j_tot[int(0.6 * xn.size):].max() / 1e6),
    )
    return j_tot, info


def jshape_invert(g, dom, xn_tab, pprime, ip_target_ma, alpha=0.8, max_passes=16,
                  axis_smooth=0.06, j_shape_override=None, bootstrap_ctx=None):
    """Self-consistent FF'(psi_N) inversion preserving the reference <j>(psi_N) shape.

    From the flux-surface-averaged toroidal current density
        <j> = -<R> p'_phys - FF'_phys <1/R> / mu0,
    we invert for FF'(psi_N) = -mu0 * (dpsi * <j> + <R> p'(psi_N)) / <1/R>
    and iterate surface averages (<R>, <1/R>), dpsi, and overall current
    amplitude against the authoritative FEM solver Ip until converged.

    ``j_shape_override`` replaces the reference-derived shape with an external
    one (``(psi_N, j)`` in any unit: only its normalised shape is used), which
    is what ``--ffprime-mode jshape-target`` feeds from a target table's current
    column.
    """
    R, Z = np.asarray(g["R"], dtype=float), np.asarray(g["Z"], dtype=float)
    psi_ax_ref = float(g["ssimag"])
    psi_bnd_ref = float(g["ssibry"])
    dpsi_ref = psi_bnd_ref - psi_ax_ref
    gref = (np.asarray(g["psirz"], dtype=float) - psi_ax_ref) / dpsi_ref
    n_psi = xn_tab.size

    xn_src = np.linspace(0.0, 1.0, int(g["nr"]))
    pp_ref = PchipInterpolator(xn_src, np.asarray(g["dpr"], dtype=float),
                               extrapolate=True)(xn_tab) * dpsi_ref
    ff_ref = PchipInterpolator(xn_src, np.asarray(g["df2"], dtype=float),
                               extrapolate=True)(xn_tab) * dpsi_ref

    ax_r_ref = float(g["rmaxis"]) if g.get("rmaxis") else None
    R0, I0, A0 = _surface_stats(R, Z, np.asarray(g["psirz"], dtype=float),
                                psi_ax_ref, psi_bnd_ref, n_psi, ax_r=ax_r_ref,
                                ax_z=float(g["zmaxis"]) if g.get("zmaxis") else None)
    j_ref = -R0 * pp_ref / dpsi_ref - ff_ref * I0 / (MU0 * dpsi_ref)
    if j_shape_override is not None:
        xn_j = np.asarray(j_shape_override[0], dtype=float)
        jj = np.asarray(j_shape_override[1], dtype=float)
        j_shape = np.interp(np.clip(xn_tab, xn_j.min(), xn_j.max()), xn_j, jj)
        peak = abs(float(j_shape[0]))
        if peak < 1e-12:                      # hollow current: normalise by the peak
            peak = float(np.max(np.abs(j_shape)))
        if peak < 1e-12:
            raise ValueError("j_shape_override is identically zero")
        j_shape = j_shape / peak
    else:
        j_shape = j_ref / abs(float(j_ref[0]))

    guess = E.make_guess(dom, psi_bnd_ref, dpsi_ref,
                         np.clip(E.bilinear(R, Z, gref, dom.R, dom.Z), 0.0, 1.0))
    ip_target_A = float(ip_target_ma) * 1e6
    amp = ip_target_A / float(np.sum(j_shape * A0))
    dpsi_cur = dpsi_ref
    psi_prev = None
    best = None
    hist = []

    for it in range(1, max_passes + 1):
        jbar = j_shape * amp
        # ``pprime`` enters here in the ENGINE's convention (per psi_N): see
        # gs_engine.assemble_load:196 ``pp = interp(...)/dpsi``.  Feeding the
        # physical dP/dpsi instead makes the Picard loop diverge (measured:
        # Ip fell to -1.0 MA, max|dq| 28.4).  bootstrap_jshape converts to
        # dP/dpsi itself because the Sauter fits are all SI.
        ffp = -MU0 * (dpsi_cur * jbar + R0 * pprime) / I0
        if axis_smooth and float(axis_smooth) > 0.0:
            ffp = smooth_ffprime_axis(xn_tab, ffp, psi_cut=float(axis_smooth))
        out = E.solve_fixed_boundary(
            dom, psi_bnd_ref, xn_tab, pprime, ffp,
            (guess if psi_prev is None else psi_prev).copy(),
            alpha=alpha, verbose=False,
        )
        psi_prev = out["psi"]
        dpsi_cur = out["dpsi"]
        grid = psi_on_regular_grid(dom, out["psi"], R, Z, gref, psi_ax_ref,
                                   psi_bnd_ref, out["psi_ax"], out["psi_bnd"], snap=0.0)
        ax_r_cur, ax_z_cur = _axis_position(dom, out["psi"])
        R0_prev, I0_prev = R0, I0
        R0, I0, A0 = _surface_stats(R, Z, grid, out["psi_ax"], out["psi_bnd"], n_psi,
                                    ax_r=ax_r_cur, ax_z=ax_z_cur)
        # The surface averages form a fixed point of their own: with the full
        # update the passes ring (2.843 -> 2.906 -> 3.039 -> 3.002 ...) and need
        # ~19 passes to settle; half relaxation halves that (10 passes).
        R0 = 0.5 * (R0_prev + R0)
        I0 = 0.5 * (I0_prev + I0)
        j_now = -R0 * pprime / dpsi_cur - ffp * I0 / (MU0 * dpsi_cur)
        hist.append(dict(
            pass_id=it, ip_ma=float(out["ip_ma"]), dpsi=float(dpsi_cur),
            j_edge_ratio=float(abs(j_now[-1] / j_now[0])) if j_now[0] else 0.0,
        ))
        if bootstrap_ctx is not None:
            # The bootstrapped shape depends on THIS pass' geometry, so it has
            # to be rebuilt from the iterate rather than frozen before the loop.
            try:
                f_tab = bootstrap_ctx["f_of_ffprime"](xn_tab, ffp)
                bootstrap_ctx["f_last"] = f_tab
            except ValueError as exc:
                # Early passes can carry an FF' whose integral drives F^2 negative;
                # F only feeds the Sauter geometry, so reusing the last admissible
                # profile is safe and keeps the pass alive instead of aborting.
                f_tab = bootstrap_ctx["f_last"]
                bootstrap_ctx["f_fallbacks"] = bootstrap_ctx.get("f_fallbacks", 0) + 1
                if bootstrap_ctx["f_fallbacks"] == 1:
                    print("[ffprime] bootstrap: FF' not admissible for F^2 (%s); "
                          "reusing the last admissible F profile" % exc)
            j_new, bs_info = bootstrap_jshape(
                xn_tab, grid, out["psi_ax"], out["psi_bnd"], R, Z, f_tab,
                pprime, dpsi_cur,
                bootstrap_ctx["ne_si"], bootstrap_ctx["te_eV"],
                bootstrap_ctx["ti_eV"], float(ip_target_ma),
                zeff=bootstrap_ctx["zeff"], bs_scale=bootstrap_ctx["bs_scale"],
                ohmic_model=bootstrap_ctx["ohmic_model"],
                tite_mode=bootstrap_ctx["tite_mode"],
                psin_cutoff=bootstrap_ctx["psin_cutoff"], R_ax=ax_r_cur)
            peak = abs(float(j_new[0]))
            if peak < 1e-12:
                peak = float(np.max(np.abs(j_new)))
            if peak > 1e-12:
                j_new = j_new / peak
                # Full step by default: the shape update converges on its own
                # (10-pass Ip history, |Ip - target| < 5e-4) and mixing only
                # smears it -- measured with relax = 0.5: q0 1.387 vs 1.341,
                # LCFS rms 28.7 vs 25.1 mm, Delta_psi 0.766 vs 0.801.
                relax = float(bootstrap_ctx.get("relax", 1.0))
                j_shape = (1.0 - relax) * j_shape + relax * j_new
                amp = ip_target_A / float(np.sum(j_shape * A0))
            hist[-1]["bootstrap"] = bs_info
        err = abs(out["ip_ma"] - float(ip_target_ma))
        if best is None or err < best[0]:
            best = (err, out, ffp.copy(), j_now.copy())
        if err < 5e-4:
            break
        amp *= ip_target_A / out["ip"]

    _, out_best, ffp_best, j_best = best
    return out_best, ffp_best, hist, j_best


def solve_case(g, dom, xn_tab, pprime, ffprime_shape, current, alpha=0.8):
    """Run the fixed-boundary solve for one FF' scaling.

    ``current``: float in MA -> rescale FF' to hit it; None -> use the shape as
    given and report whatever Ip comes out.
    """
    psi_ax_ref = float(g["ssimag"])
    psi_bnd = float(g["ssibry"])
    dpsi_ref = psi_bnd - psi_ax_ref
    gref = (g["psirz"] - psi_ax_ref) / dpsi_ref

    guess = E.make_guess(dom, psi_bnd, dpsi_ref,
                         np.clip(E.bilinear(g["R"], g["Z"], gref, dom.R, dom.Z), 0.0, 1.0))

    hist = []
    out = E.solve_fixed_boundary(dom, psi_bnd, xn_tab, pprime, ffprime_shape,
                                 guess, alpha=alpha, verbose=False)
    hist.append(dict(k=1.0, ip=out["ip_ma"]))
    if current is None:
        return out, 1.0, hist, psi_ax_ref, psi_bnd, dpsi_ref

    target = float(current)
    k = 1.0
    for it in range(8):
        ip_p = out["ip_p"] / 1e6
        ip_f = out["ip_f"] / 1e6
        if ip_f == 0.0:
            raise RuntimeError("FF' part of Ip is zero; cannot rescale to %g MA" % target)
        k_new = k + (target - out["ip_ma"]) / ip_f
        if abs(out["ip_ma"] - target) < 1e-5:
            break
        k = k_new
        guess = out["psi"].copy()
        out = E.solve_fixed_boundary(dom, psi_bnd, xn_tab, pprime, ffprime_shape * k,
                                     guess, alpha=alpha, verbose=False)
        hist.append(dict(k=k, ip=out["ip_ma"]))
    return out, k, hist, psi_ax_ref, psi_bnd, dpsi_ref


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reference", required=True,
                    help="reference EQDSK/g-file supplying the GEOMETRY: its "
                         "psi=ssibry contour is the LCFS boundary of the solve, "
                         "and its X-point/limiter layout is preserved.  The "
                         "profiles in it are NOT reused unless you ask for them.")
    ap.add_argument("--target", required=True,
                    help="target profile table (.csv/.tsv/.xlsx): psi_N, ne, Te, Ti")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--lc", type=float, default=0.03, help="mesh size, m")
    ap.add_argument("--edge-snap", type=float, default=0.0,
                    help="blend psi towards the reference level sets within this "
                         "distance (m) inside the LCFS; 0 = off.  Use ~lc to keep "
                         "the X point exactly where the reference puts it (the "
                         "LCFS polygon is coarser than the mesh near the saddle)")
    ap.add_argument("--pin-axis-psi", dest="pin_axis_psi", action="store_true",
                    default=True,
                    help="shift the whole psi field by a constant so that psi at "
                         "the magnetic axis equals the reference value (default: on; "
                         "psi_bnd then moves instead).  This is a pure gauge shift: "
                         "every flux surface, hence the X point, is unchanged")
    ap.add_argument("--no-pin-axis-psi", dest="pin_axis_psi", action="store_false",
                    help="keep psi_bnd at the reference value and let psi_ax float"
                         " (the historical behaviour)")
    ap.add_argument("--current", default="auto",
                    help="'auto' (keep the Ip the target produces, or reference Ip "
                         "when --ffprime-mode=jshape-ref) or a number in MA")
    ap.add_argument("--ffprime-mode",
                    choices=("reference", "jshape-ref", "jshape-target",
                             "sauter-bootstrap", "file"),
                    default="reference",
                    help="how to choose the FF'(psi_N) profile: 'reference' scales "
                         "the reference g-file df2 shape; 'jshape-ref' backs out "
                         "FF' self-consistently to match the reference <j>(psi_N) "
                         "shape (keeping j_edge/j_axis ~ 7e-8) and target Ip; "
                         "'jshape-target' does the same for a <j>(psi_N) SHAPE read "
                         "from the target table's current column (or --jshape-file), "
                         "falling back to --jshape-fallback when there is none; "
                         "'sauter-bootstrap' builds <j> = j_bs(Sauter) + j_oh "
                         "(Spitzer T_e^3/2 shape) on every pass and lets the "
                         "bootstrap fraction follow from Ip; "
                         "'file' reads FF'(psi_N) from --ffprime-file")
    ap.add_argument("--jshape-file", default=None,
                    help="external current-shape file for --ffprime-mode "
                         "jshape-target: same CSV/.xlsx layout as --target, read by "
                         "its j_tor / currdens column; overrides --target's own column")
    ap.add_argument("--jshape-fallback", choices=("jshape-ref", "sauter-bootstrap"),
                    default="jshape-ref",
                    help="what --ffprime-mode jshape-target does when the target "
                         "table has no current column (default: jshape-ref; "
                         "sauter-bootstrap falls through to the Sauter branch)")
    ap.add_argument("--bs-scale", type=float, default=1.0,
                    help="multiply the Sauter bootstrap current by this factor "
                         "(default 1.0; a debug lever, not a physics knob)")
    ap.add_argument("--zeff", type=float, default=1.0,
                    help="effective charge fed to the Sauter fits (default 1.0, "
                         "matching JOREK's hard-coded ZZ = 1)")
    ap.add_argument("--ohmic-model", choices=("spitzer", "flat"), default="spitzer",
                    help="shape of the ohmic part of <j> in --ffprime-mode "
                         "sauter-bootstrap: 'spitzer' uses the T_e^3/2 shape set by "
                         "a constant loop voltage, 'flat' spreads it evenly")
    ap.add_argument("--tite-mode", choices=("table", "equal"), default="table",
                    help="which temperatures drive the Sauter fits: 'table' uses the "
                         "target table's own T_e and T_i; 'equal' uses the "
                         "single-fluid T = (T_e+T_i)/2, which is what a JOREK run "
                         "with with_TiTe=.false. can actually represent")
    ap.add_argument("--bs-psin-cutoff", type=float, default=1.0,
                    help="zero the bootstrap current beyond this psi_N via a tanh "
                         "taper (default 1.0 = no cut; JOREK's own default 0.95 "
                         "would cut a pedestal-top bump)")
    ap.add_argument("--ffprime-file", default=None,
                    help="path to .npz (keys xn, ffp) or 2-column ASCII file for "
                         "--ffprime-mode file")
    ap.add_argument("--ffprime-axis-smooth", type=float, default=None,
                    help="psi_N blend width for removing near-axis FF' grid-bin "
                         "jumps via robust quadratic fit (default: 0.06 for "
                         "--ffprime-mode file/jshape-ref, 0 for reference; pass "
                         "0 to disable)")
    ap.add_argument("--exterior-mode",
                    choices=("free-boundary", "ip-affine", "affine"),
                    default="free-boundary",
                    help="how to build the global (R, Z) field outside the LCFS: "
                         "'free-boundary' (default) solves the full-box P2 delta-psi "
                         "GS equation with virtual PF coil feedback so X-points "
                         "and divertor legs stay pinned to < 1 mm even after JOREK "
                         "re-solves GS inside the first wall; 'ip-affine' rescales "
                         "the exterior by Ip_new/Ip_ref (Ampere-consistent); "
                         "'affine' is the historical dpsi_new/dpsi_ref rescaling")
    ap.add_argument("--fb-lc", type=float, default=0.06,
                    help="P2 triangle size (m) for --exterior-mode free-boundary "
                         "(default 0.06 m -> 0.03 m P2 node spacing)")
    ap.add_argument("--fb-iters", type=int, default=20,
                    help="outer coil-feedback iterations for free-boundary mode")
    ap.add_argument("--fb-lam", type=float, default=1e-5,
                    help="dimensionless Tikhonov regularization on virtual PF coils "
                         "(default 1e-5; lower values tighten LCFS/strike fit)")
    ap.add_argument("--wall-file", default=None,
                    help="optional limiter/wall polygon file (JOREK namelist with "
                         "R_limiter/Z_limiter or 2-column R Z text) used to pin "
                         "divertor strike points and run --verify-jorek")
    ap.add_argument("--strike-weight", type=float, default=15.0,
                    help="geometric weight for pinning divertor strike points on "
                         "the wall in free-boundary mode (default 15.0, 0 = off)")
    ap.add_argument("--f-anchor", choices=("edge", "axis"), default="edge",
                    help="where to anchor F(psi) when integrating FF': 'edge' "
                         "(default) pins F(1) = f_ref[-1] = R0*B_T0 (vacuum field "
                         "matching JOREK F0); 'axis' pins F(0) = f_ref[0]")
    ap.add_argument("--verify-jorek", action="store_true", default=False,
                    help="run an independent full-wall P2 JOREK-like GS check on "
                         "the written 4 files and record post-JOREK X-point drift")
    ap.add_argument("--ffprime-tilt", type=float, default=0.0,
                    help="linear tilt of the reference FF' shape: "
                         "FF'(psi_N) *= 1 + tilt*(2*psi_N - 1).  tilt>0 moves "
                         "current from the core to the edge, tilt<0 the other way "
                         "round.  This is the SHAPE freedom that moves the "
                         "Shafranov shift (hence the magnetic axis) when the axis "
                         "and LCFS fluxes are pinned.  Changes q and Ip by design")
    ap.add_argument("--alpha", type=float, default=0.8)
    ap.add_argument("--psi-max", type=float, default=None,
                    help="psi_N upper bound of the JOREK profile files; default "
                         "= 1.0 + sol_extension, where sol_extension defaults to "
                         "the 0.4 that eqdsk2jorek.f90 uses")
    ap.add_argument("--sol-extension", type=float, default=0.4,
                    help="psi_N width of the SOL ramp beyond the LCFS (default 0.4, "
                         "matching eqdsk2jorek.f90:427)")
    ap.add_argument("--n-psi", type=int, default=None,
                    help="psi samples over 0..1 in the profile files; default = the "
                         "g-file's nr (so the abscissa matches the reference)")
    ap.add_argument("--central-density", type=float, default=None,
                    help="namelist central_density in 1e20 m-3.  Default = the "
                         "target's axis ne in those units, which makes rho_axis=1.")
    ap.add_argument("--sol-rho-floor", default="0.01",
                    help="density floor the SOL decays to, in JOREK code units "
                         "(1 code unit = central_density * 1e20 m-3).  0.01 is "
                         "~1.0e18 m-3 and matches the reference 3900 case.  "
                         "Pass 'none' (or <=0) to keep the historical flat "
                         "clamp at the separatrix value.")
    ap.add_argument("--sol-rho-width", default="none",
                    help="exponential decay length of the SOL density in psi_N.  "
                         "'none' (default) uses the C1-natural length L0 = "
                         "(rho_sep - floor)/|d rho/d psi|, measured 0.036887 for "
                         "the EHL target.  A shorter value switches to the damped "
                         "branch, which stays C1 and monotone.")
    ap.add_argument("--sol-T-floor", default="1.0e-4",
                    help="temperature floor the SOL decays to, in JOREK code "
                         "units.  1e-4 is ~5.17 eV and matches the reference 3900 "
                         "case.  Pass 'none' (or <=0) for the historical flat "
                         "clamp.")
    ap.add_argument("--sol-T-width", default="0.020",
                    help="exponential decay length of the SOL temperature in "
                         "psi_N (default 0.020, the damped branch).  Pass 'none' "
                         "for the C1-natural length.")
    args = ap.parse_args(argv)

    os.makedirs(args.outdir, exist_ok=True)
    rep = {"parameters": vars(args)}


    # ---------------------------------------------------------------- reference
    g = io.read_eqdsk(args.reference)
    R, Z = g["R"], g["Z"]
    psi_ax_ref = float(g["ssimag"])
    psi_bnd = float(g["ssibry"])
    dpsi_ref = psi_bnd - psi_ax_ref
    gref = (g["psirz"] - psi_ax_ref) / dpsi_ref
    ip_ref = float(g["xip"]) / 1e6
    rep["reference"] = dict(path=args.reference, nr=int(g["nr"]), nz=int(g["nz"]),
                            psi_ax=psi_ax_ref, psi_bnd=psi_bnd, dpsi=dpsi_ref,
                            ip_ma=ip_ref, q0=float(np.asarray(g["q"])[0]))

    # ---------------------------------------------------------------- domain
    # Level 1.0 can be degenerate on an eqdsk whose LCFS lands exactly on a grid
    # node (the march finds no interior crossing and returns None).  Fall back a
    # few thousandths of psi_N and record which level actually built the domain.
    poly = CT.contour_path(R, Z, gref, 1.0)
    dom_level = 1.0
    if poly is None:
        for lc_try in (0.999, 0.998, 0.995, 0.99):
            poly = CT.contour_path(R, Z, gref, lc_try)
            if poly is not None:
                dom_level = float(lc_try)
                break
    if poly is None:
        raise SystemExit("cannot trace the LCFS contour of %s at psi_N = 1.0 "
                         "(nor at 0.999/0.998/0.995/0.99)" % args.reference)
    if np.allclose(poly[0], poly[-1]):
        poly = poly[:-1]
    dom = E.LCFSDomain(poly, lc=args.lc)
    rep["domain"] = dict(vertices=int(poly.shape[0]), nodes=int(dom.n),
                         triangles=int(dom.mesh.t.shape[1]),
                         area_m2=dom.area, lc=args.lc,
                         h=dom.h, psi_n_level=float(dom_level))

    # ---------------------------------------------------------------- profiles
    # The solver abscissa is 0..1 (the LCFS); n_psi is the reference g-file's
    # resolution so that the file abscissa and the reference agree point for
    # point.  Both are derived, never assumed.
    n_psi = int(args.n_psi) if args.n_psi else int(g["nr"])
    xn_tab = np.linspace(0.0, 1.0, n_psi)
    psn, ne, te, ti, p_target = load_target(args.target)
    p_tab, ne_tab, te_tab, ti_tab, pprime = build_tables(psn, ne, te, ti, p_target, xn_tab)

    n_src = np.asarray(g["dpr"]).size
    xn_src = np.linspace(0.0, 1.0, n_src)
    # ---- derivative convention (measured, not assumed) -------------------
    # A g-file stores derivatives w.r.t. the PHYSICAL poloidal flux
    # (df2 = dF^2/dpsi, dpr = dp/dpsi), while this solver -- like
    # build_tables() -- works w.r.t. psi_N in [0, 1]:
    #     d/dpsi_N = d/dpsi * Delta_psi .
    # On the EHL 3900 reference dpr / (dp/dpsi_N) = +1.87 = 1/0.5362 = 1/Delta_psi,
    # which fixes the convention.  Reading df2 raw into a per-psi_N slot
    # over-weights the FF' current by 1/Delta_psi (~1.9x): measured cost was
    # +10% Ip and a 14 mm inward axis on the identity test.
    dpr_ref = np.asarray(g["dpr"], dtype=float)
    dpn_ref = np.gradient(np.asarray(g["p"], dtype=float), xn_src)
    rep["conventions"] = dict(
        dpsi_ref=float(dpsi_ref),
        dpr_over_dpn=float(np.median(dpr_ref[:-1] / dpn_ref[:-1])),
    )
    ffprime_shape = (PchipInterpolator(xn_src, np.asarray(g["df2"], dtype=float),
                                       extrapolate=True)(xn_tab) * dpsi_ref)
    # Scale the shape so its axis value matches the reference's AXIS value
    # exactly.  The shape is only used to distribute FF'; the Ip controller
    # sets the amplitude (k).  Without this normalisation the shape carries an
    # arbitrary overall scale from wherever it was sampled.
    # NOTE: renormalising a shape that is already ~1 at the axis is a no-op for
    # the EHL reference; it exists so that a g-file whose df2 happens to be
    # tiny (or huge) behaves identically.
    # (kept as plain scaling -- see solve_case for where k is applied)

    # FF' SHAPE tilt: a linear tilt in psi_N, applied to the shape itself so
    # that every downstream use (solve, f table, written df2) sees the same
    # profile.  This is the only shape handle on the Shafranov shift once the
    # axis flux, the LCFS flux and the LCFS geometry are all pinned; it moves
    # the axis at the price of q(psi) and Ip.
    ffp_tilt = float(args.ffprime_tilt or 0.0)
    if ffp_tilt:
        ffprime_shape = ffprime_shape * (1.0 + ffp_tilt * (2.0 * xn_tab - 1.0))
        if ffprime_shape.min() < 0 < np.asarray(g["df2"]).max():
            rep.setdefault("warnings", []).append(
                "FF' tilt %.3f makes FF' negative somewhere (min %.3e): the "
                "current density reverses sign in that region"
                % (ffp_tilt, ffprime_shape.min()))

    rep["profiles"] = dict(
        target_csv=args.target,
        p_axis_kPa=float(p_tab[0]) / 1e3,
        p_edge_kPa=float(p_tab[-1]) / 1e3,
        ne_axis_m3=float(ne_tab[0]),
        Te_axis_keV=float(te_tab[0]),
        Ti_axis_keV=float(ti_tab[0]),
        pprime_min=float(pprime.min()),
        pprime_max=float(pprime.max()),
        ffprime_axis=float(ffprime_shape[0]),
        ffprime_edge=float(ffprime_shape[-1]),
        ffprime_tilt=ffp_tilt,
    )

    # ---------------------------------------------------------------- solve
    current = None if str(args.current).lower() in ("auto", "none") else float(args.current)
    ff_mode = getattr(args, "ffprime_mode", "reference")
    # --ffprime-mode jshape-target reproduces an EXTERNAL current shape.  When the
    # target table has no current-density column we fall back to --jshape-fallback
    # and record it -- never silently, never into a different physics mode.
    j_shape_src = None
    jshape_fell_back = False
    if ff_mode == "jshape-target":
        psn_j, j_tab = load_target_jshape(getattr(args, "jshape_file", None), args.target)
        if j_tab is None:
            fb = str(getattr(args, "jshape_fallback", "jshape-ref") or "jshape-ref")
            ff_mode = "sauter-bootstrap" if fb == "sauter-bootstrap" else "jshape-ref"
            jshape_fell_back = True
            rep.setdefault("warnings", []).append(
                "jshape-target fell back to %s: neither --jshape-file nor %s carries a "
                "current-density column" % (ff_mode, args.target))
            print("[ffprime] jshape-target -> %s (no current column in %s)"
                  % (ff_mode, args.target))
        else:
            j_shape_src = (np.asarray(psn_j, dtype=float), np.asarray(j_tab, dtype=float))
            print("[ffprime] jshape-target: current shape from %d rows, j(0) = %+.4f"
                  % (len(psn_j), float(j_tab[0])))

    bs_ctx = None
    if ff_mode == "sauter-bootstrap":
        # F(psi_N) has to be rebuilt from the pass' own FF', exactly the way the
        # final profile table is written (same anchor), otherwise the geometry the
        # Sauter fit sees would belong to a different equilibrium.
        f_ref_tab = np.asarray(g["f"], dtype=float)
        if str(getattr(args, "f_anchor", "edge")) == "edge":
            f_edge_ref = float(f_ref_tab[-1])
            f_of_ffprime = lambda xn, ffp: E.f_from_ffprime_edge(xn, ffp, f_edge_ref)
        else:
            f0_ref = float(f_ref_tab[0])
            f_of_ffprime = lambda xn, ffp: E.f_from_ffprime(xn, ffp, f0_ref)
        bs_ctx = dict(
            pprime=pprime,
            ne_si=ne_tab,
            te_eV=te_tab * 1e3,
            ti_eV=ti_tab * 1e3,
            zeff=float(getattr(args, "zeff", 1.0)),
            bs_scale=float(getattr(args, "bs_scale", 1.0)),
            ohmic_model=str(getattr(args, "ohmic_model", "spitzer")),
            tite_mode=str(getattr(args, "tite_mode", "table")),
            psin_cutoff=float(getattr(args, "bs_psin_cutoff", 1.0)),
            f_of_ffprime=f_of_ffprime,
            f_last=np.interp(xn_tab, np.linspace(0.0, 1.0, f_ref_tab.size), f_ref_tab),
        )
        print("[ffprime] sauter-bootstrap: zeff=%.2f, tite_mode=%s, ohmic=%s, "
              "bs_scale=%.3f, psin_cutoff=%.2f"
              % (bs_ctx["zeff"], bs_ctx["tite_mode"], bs_ctx["ohmic_model"],
                 bs_ctx["bs_scale"], bs_ctx["psin_cutoff"]))

    ax_sm_arg = getattr(args, "ffprime_axis_smooth", None)
    if ax_sm_arg is None:
        axis_smooth = (0.04 if ff_mode == "sauter-bootstrap"
                       else 0.06 if ff_mode in ("file", "jshape-ref", "jshape-target")
                       else 0.0)
    else:
        axis_smooth = max(0.0, float(ax_sm_arg))
    ffp_axis_raw = None
    j_now = None
    if ff_mode in ("jshape-ref", "jshape-target", "sauter-bootstrap"):
        ip_tgt = ip_ref if current is None else float(current)
        out, ffprime_use, hist, j_now = jshape_invert(
            g, dom, xn_tab, pprime, ip_tgt, alpha=args.alpha,
            axis_smooth=axis_smooth, j_shape_override=j_shape_src,
            bootstrap_ctx=bs_ctx)
        k = 1.0
    elif ff_mode == "file":
        if not args.ffprime_file:
            raise ValueError("--ffprime-mode file requires --ffprime-file")
        ffprime_file_arr = load_ffprime_file(args.ffprime_file, xn_tab)
        ffp_axis_raw = float(ffprime_file_arr[0])
        if axis_smooth > 0.0:
            ffprime_file_arr = smooth_ffprime_axis(xn_tab, ffprime_file_arr,
                                                   psi_cut=axis_smooth)
        out, k, hist, _, _, _ = solve_case(g, dom, xn_tab, pprime, ffprime_file_arr,
                                           current, alpha=args.alpha)
        ffprime_use = ffprime_file_arr * k
    else:
        ffprime_use_in = (smooth_ffprime_axis(xn_tab, ffprime_shape, psi_cut=axis_smooth)
                          if axis_smooth > 0.0 else ffprime_shape)
        out, k, hist, _, _, _ = solve_case(g, dom, xn_tab, pprime, ffprime_use_in,
                                           current, alpha=args.alpha)
        ffprime_use = ffprime_use_in * k

    rep["profiles"]["ffprime_axis_smooth"] = float(axis_smooth)
    rep["profiles"]["ffprime_used_axis"] = float(ffprime_use[0])
    rep["profiles"]["ffprime_used_edge"] = float(ffprime_use[-1])
    if ffp_axis_raw is not None:
        rep["profiles"]["ffprime_file_axis_raw"] = float(ffp_axis_raw)

    rep["solve"] = dict(iters=out["iters"], change=out["change"],
                        residual_rel=out["residual_rel"],
                        psi_ax=out["psi_ax"], psi_bnd=out["psi_bnd"],
                        dpsi=out["dpsi"], dpsi_ratio=out["dpsi"] / dpsi_ref,
                        ip_ma=out["ip_ma"], ip_p_ma=out["ip_p"] / 1e6,
                        ip_f_ma=out["ip_f"] / 1e6, k_ffprime=k,
                        ffprime_mode=ff_mode, history=hist)
    if jshape_fell_back:
        rep["solve"]["ffprime_mode_requested"] = "jshape-target"
        rep["solve"]["ffprime_mode_effective"] = ff_mode
    if bs_ctx is not None:
        bs_last = next((h["bootstrap"] for h in reversed(hist) if h.get("bootstrap")), None)
        if bs_last is not None:
            rep["bootstrap"] = dict(bs_last)
            rep["bootstrap"]["passes"] = len(hist)
            rep["bootstrap"]["f_bs_history"] = [
                float(h["bootstrap"]["f_bs"]) for h in hist if h.get("bootstrap")]
    if ff_mode == "jshape-target":
        rep["solve"]["jshape_source"] = ("--jshape-file" if getattr(args, "jshape_file", None)
                                         else "--target")
    if j_now is not None:
        rep["solve"]["j_axis"] = float(j_now[0])
        rep["solve"]["j_edge_over_axis"] = float(abs(j_now[-1] / j_now[0])) if j_now[0] else 0.0

    if k < 0:
        rep["warnings"] = rep.get("warnings", []) + [
            "k_ffprime is NEGATIVE (%.4f): the reference FF' had to be reversed to "
            "hold Ip = %.3f MA. The target pressure support exceeds the reference at "
            "this current. Re-run with --current auto to keep the target profiles and "
            "report the Ip they produce." % (k, float(current))]

    psi = out["psi"]
    psi_ax_new = out["psi_ax"]
    psi_bnd_new = out["psi_bnd"]
    dpsi_out = out["dpsi"]
    ip_out = out["ip"]
    ip_p_out = out["ip_p"]
    ip_f_out = out["ip_f"]

    # ---------------------------------------------------------------- grid map
    ext_mode = getattr(args, "exterior_mode", "free-boundary")
    wall_poly_opt = (FB.load_wall_polygon(args.wall_file)
                     if getattr(args, "wall_file", None) else None)
    fb_res = None
    if ext_mode == "free-boundary":
        fb_res = FB.solve_free_boundary(
            g, poly, xn_tab, pprime, ffprime_use,
            lc=float(getattr(args, "fb_lc", 0.06)),
            n_outer=int(getattr(args, "fb_iters", 20)),
            lam=float(getattr(args, "fb_lam", 1e-5)),
            wall_poly=wall_poly_opt,
            strike_weight=float(getattr(args, "strike_weight", 15.0)),
        )
        # Rev 3 Q2 at the EQUILIBRIUM level: the Picard loop closes on its own
        # <j_phi> integral, but the free-boundary Ip lands ~1.2% off because the
        # PF coil solve reshapes psi_bnd (and the p'/FF' split recomputes).  Fix
        # it ADDITIVELY on the ohmic component: moving ip_tgt only moves `need`,
        # hence c_oh*j_oh -- j_bs and j_PS are untouched.  Never rescale the
        # whole FF' profile by target/measured: at high beta_p ip_f is negative
        # and a blanket rescale pushes Ip the wrong way.
        ip_tgt_ma = float(current) if current is not None else float(out["ip_ma"])
        # Only the modes that go through jshape_invert may be corrected here.
        # For --ffprime-mode reference/file the user's FF' is authoritative, and
        # re-entering jshape_invert would silently overwrite it.
        bias = 0.0
        for _pass in ((1, 2) if ff_mode in ("sauter-bootstrap", "jshape-ref",
                                           "jshape-target") else ()):
            ip_fb = float(fb_res["ip_ma"])
            di = ip_tgt_ma - ip_fb
            if abs(di) <= 5e-3 * abs(ip_tgt_ma):
                break
            bias += di
            print("[ip] free-boundary correction %d: %.4f -> %.4f MA "
                  "(bias %+.4f MA on the ohmic part)"
                  % (_pass, ip_fb, ip_tgt_ma, bias))
            out, ffprime_use, hist, j_now = jshape_invert(
                g, dom, xn_tab, pprime, ip_tgt_ma + bias, alpha=args.alpha,
                axis_smooth=axis_smooth, j_shape_override=j_shape_src,
                bootstrap_ctx=bs_ctx)
            psi = out["psi"]
            psi_ax_new = out["psi_ax"]
            psi_bnd_new = out["psi_bnd"]
            dpsi_out = out["dpsi"]
            ip_out = out["ip"]
            ip_p_out = out["ip_p"]
            ip_f_out = out["ip_f"]
            # keep the recorded summary in step with the corrected solve
            rep.setdefault("solve", {})["history"] = hist
            if out.get("bootstrap") is not None:
                rep["solve"]["bootstrap"] = out["bootstrap"]
            rep.setdefault("profiles", {})["ffprime_used_axis"] = float(ffprime_use[0])
            rep["profiles"]["ffprime_used_edge"] = float(ffprime_use[-1])
            fb_res = FB.solve_free_boundary(
                g, poly, xn_tab, pprime, ffprime_use,
                lc=float(getattr(args, "fb_lc", 0.06)),
                n_outer=int(getattr(args, "fb_iters", 20)),
                lam=float(getattr(args, "fb_lam", 1e-5)),
                wall_poly=wall_poly_opt,
                strike_weight=float(getattr(args, "strike_weight", 15.0)),
            )
            rep.setdefault("solve", {})["ip_correction"] = {
                "passes": _pass, "start_ma": ip_fb, "bias_ma": di,
                "final_ma": float(fb_res["ip_ma"])}
        psi_grid = fb_res["psi_grid"]
        psi_ax_new = fb_res["psi_ax"]
        psi_bnd_new = fb_res["psi_bnd"]
        dpsi_out = fb_res["dpsi"]
        ip_out = fb_res["ip"]
        ip_p_out = fb_res["ip_p"]
        ip_f_out = fb_res["ip_f"]
        ax_r, ax_z = fb_res["axis_r"], fb_res["axis_z"]
        rep["free_boundary"] = dict(
            ip_ma=fb_res["ip_ma"],
            ip_p_ma=fb_res["ip_p"] / 1e6,
            ip_f_ma=fb_res["ip_f"] / 1e6,
            dpsi=fb_res["dpsi"],
            dpsi_ratio=fb_res["dpsi"] / dpsi_ref,
            lcfs_rms_mm=fb_res["lcfs_rms_mm"],
            leg_rms_mm=fb_res["leg_rms_mm"],
            max_coil_kA=fb_res["max_coil_kA"],
            updown_asym=fb_res["updown_asym"],
            is_sym=fb_res["is_sym"],
            xpoint_drift_mm=fb_res["xpoint_drift_mm"],
            strike_drift_mm=fb_res["strike_drift_mm"],
        )
        # Keep solve summary aligned with the authoritative global equilibrium
        rep["solve"]["ip_ma"] = fb_res["ip_ma"]
        rep["solve"]["ip_p_ma"] = fb_res["ip_p"] / 1e6
        rep["solve"]["ip_f_ma"] = fb_res["ip_f"] / 1e6
        rep["solve"]["psi_ax"] = psi_ax_new
        rep["solve"]["psi_bnd"] = psi_bnd_new
        rep["solve"]["dpsi"] = dpsi_out
        rep["solve"]["dpsi_ratio"] = dpsi_out / dpsi_ref
    elif ext_mode == "ip-affine":
        ip_scale = float(ip_out) / float(g["xip"]) if float(g["xip"]) != 0.0 else None
        psi_grid = psi_on_regular_grid(dom, psi, R, Z, gref, psi_ax_ref, psi_bnd,
                                       psi_ax_new, psi_bnd_new, snap=args.edge_snap,
                                       ip_scale=ip_scale)
        if FB.is_updown_symmetric(Z, np.asarray(g["psirz"], dtype=float), dpsi_ref):
            psi_grid = 0.5 * (psi_grid + psi_grid[::-1, :])
        ax_r, ax_z = _axis_position(dom, psi)
    else:
        psi_grid = psi_on_regular_grid(dom, psi, R, Z, gref, psi_ax_ref, psi_bnd,
                                       psi_ax_new, psi_bnd_new, snap=args.edge_snap)
        ax_r, ax_z = _axis_position(dom, psi)

    diff = (psi_grid - np.asarray(g["psirz"], dtype=float)) / dpsi_ref
    rep["grid_map"] = dict(mode=ext_mode,
                           rms_vs_reference=float(np.sqrt(np.mean(diff ** 2))),
                           max_vs_reference=float(np.abs(diff).max()))

    # ---------------------------------------------------------------- q
    f_anchor = getattr(args, "f_anchor", "edge")
    if f_anchor == "edge":
        f_edge = float(np.asarray(g["f"], dtype=float)[-1])
        f_tab = E.f_from_ffprime_edge(xn_tab, ffprime_use, f_edge)
    else:
        f0 = float(np.asarray(g["f"], dtype=float)[0])
        f_tab = E.f_from_ffprime(xn_tab, ffprime_use, f0)

    if fb_res is not None:
        spl_fb = RectBivariateSpline(Z, R, psi_grid, kx=3, ky=3)
        psi_for_q = np.array([float(spl_fb(z, r)[0, 0]) for r, z in zip(dom.R, dom.Z)])
    else:
        psi_for_q = psi
    xn_q, qvals = E.q_profile(dom, psi_for_q, psi_ax_new, psi_bnd_new, f_tab,
                              levels=np.linspace(0.02, 0.98, 25))
    q_ref_tab = np.asarray(g["q"], dtype=float)
    q_ref_at = np.interp(xn_q, np.linspace(0.0, 1.0, q_ref_tab.size), q_ref_tab)
    rep["q"] = dict(psi_n=[float(v) for v in xn_q], q=[float(v) for v in qvals],
                    q_ref=[float(v) for v in q_ref_at],
                    max_abs_diff=float(np.abs(qvals - q_ref_at).max()) if qvals.size else None,
                    q0=float(qvals[0]) if qvals.size else None,
                    f_anchor=f_anchor,
                    f_axis=float(f_tab[0]),
                    f_edge=float(f_tab[-1]))

    # ------------------------------------------------------- gauge: pin psi_ax
    if getattr(args, "pin_axis_psi", False):
        shift = psi_ax_ref - psi_ax_new
        psi_grid = psi_grid + shift
        psi_ax_new += shift
        psi_bnd_new += shift
        rep["psi_gauge_shift"] = float(shift)

    # ---------------------------------------------------------------- write eqdsk
    out_g = dict(g)
    out_g["nr"], out_g["nz"] = int(g["nr"]), int(g["nz"])
    out_g["psirz"] = psi_grid
    out_g["ssimag"] = psi_ax_new
    out_g["ssibry"] = psi_bnd_new
    out_g["xip"] = ip_out                         # amperes
    out_g["rmaxis"], out_g["zmaxis"] = ax_r, ax_z
    rep["axis"] = dict(r=ax_r, z=ax_z)
    nr = int(g["nr"])
    xn_file = np.linspace(0.0, 1.0, nr)
    out_g["f"] = np.interp(xn_file, xn_tab, f_tab)
    out_g["p"] = np.interp(xn_file, xn_tab, p_tab)
    out_g["df2"] = np.interp(xn_file, xn_tab, ffprime_use / dpsi_out)
    out_g["dpr"] = np.interp(xn_file, xn_tab, pprime / dpsi_out)
    if qvals.size >= 2:
        out_g["q"] = np.interp(xn_file, xn_q, qvals)
    else:
        out_g["q"] = q_ref_tab

    eq_path = os.path.join(args.outdir, "eqdsk_new.dat")
    io.write_eqdsk(eq_path, out_g)
    rep["outputs"] = dict(eqdsk=eq_path)

    # ---------------------------------------------------------------- JOREK profiles
    # Abscissa copied from the GENERATOR, not from a naive uniform split:
    #   eqdsk2jorek.f90:387-388  n_sol = (n_psi-1)/2 ; n_ext = n_psi + n_sol
    #   eqdsk2jorek.f90:425      psi_ext(1:n_psi) = psi(1:n_psi)      (0 -> 1, 129 pts)
    #   eqdsk2jorek.f90:427      psi_ext(i) = 1.0 + 0.4*(i-n_psi)/n_sol (1.00625 -> 1.4)
    # So the file is NOT uniformly spaced: the core leg is 1/128 apart and the
    # SOL leg is 0.4/64 apart, with a step change at psi_N = 1.  Reproducing
    # that exactly keeps the delivered files interchangeable with the ones the
    # production case was tuned against.
    n_psi_core = int(args.n_psi) if args.n_psi else int(g["nr"])
    n_sol = (n_psi_core - 1) // 2
    psi_max = float(args.psi_max) if args.psi_max is not None \
        else 1.0 + float(args.sol_extension)
    psi_core = np.linspace(0.0, 1.0, n_psi_core)
    psi_sol = 1.0 + (psi_max - 1.0) * (np.arange(1, n_sol + 1, dtype=float) / float(n_sol))
    psi_file = np.concatenate([psi_core, psi_sol])

    def on_core(arr):
        """Sample a psi_N-domain array on the CORE abscissa (psi_N in [0, 1])."""
        return np.interp(psi_core, xn_tab, arr)

    def on_psi_file(arr):
        """Sample on the full file abscissa (core + SOL), holding the edge."""
        return np.interp(psi_file, xn_tab, arr)

    # Density in JOREK code units: rho_code = n_e / n0 with n0 = central_density
    # in 1e20 m-3 (namelist).  Cross-checked against the production case: its
    # axis density is exactly 1.0 for ne_axis = 9.60672e19 and n0 = 0.96067e20.
    # Default n0 = the target's own axis density, so rho_axis = 1 exactly.
    cd = float(args.central_density) if args.central_density is not None \
        else float(ne_tab[0]) / 1e20
    args.central_density = cd
    n0 = cd * 1e20
    rho_core = on_core(ne_tab) / n0

    # Density in the SOL: C1 decay to a floor instead of the historical flat
    # clamp.  The clamp pinned jorek_density at 0.1349256 for all psi_N >= 1
    # and left a C0 kink whose d2 rho/d psi2 = 1381 (JOREK derivProf on v5)
    # against 834 on the reference 3900 case.
    rho_floor = _parse_floor(getattr(args, "sol_rho_floor", "0.01"))
    rho_width = _parse_floor(getattr(args, "sol_rho_width", "none"))
    rho_sol = extend_sol_c1(psi_core, rho_core, psi_sol, rho_floor, rho_width)
    rho_file = np.concatenate([rho_core, rho_sol])

    # Temperature from the pressure, exactly as eqdsk2jorek.f90:457 does:
    #     T_code = p_SI * mu0 / rho_code
    # This identity is what makes rho*T/mu0 reproduce the g-file pressure
    # column, and it is self-checking: verified axis value 0.710111 for the
    # production case, digit for digit.  NOTE: dividing by rho_core (NOT the
    # extrapolated rho_file) keeps the CORE bit-identical to v5; the SOL
    # temperature is extended separately, which is the whole point of the
    # change (30.0 eV plateau vs the reference's 5.17 eV).
    p_core = on_core(p_tab) * MU0 / rho_core
    T_floor = _parse_floor(getattr(args, "sol_T_floor", "1.0e-4"))
    T_width = _parse_floor(getattr(args, "sol_T_width", "0.020"))
    T_sol = extend_sol_c1(psi_core, p_core, psi_sol, T_floor, T_width)
    p_file = np.concatenate([p_core, T_sol])

    # FF' with the generator's separatrix cut-off (eqdsk2jorek.f90:451-452):
    #     df2 *= 0.5 - 0.5*tanh((psi_N - 1)/0.005)
    # which leaves the axis value untouched (tanh(-200) = -1 -> factor 1) and
    # drives it to zero at psi_N = 1, staying zero into the SOL.  Without it the
    # edge value is held constant and JOREK sees a parallel-current drive in the
    # scrape-off layer.
    psi_sep, sig_sep = 1.0, 0.005
    # ffprime_use is d/dpsi_N; divide by the authoritative dpsi_out so that
    # jorek_ffprime matches eqdsk_new.dat's df2 column (d/dpsi_phys) 1:1 on the
    # core before applying eqdsk2jorek's separatrix tanh cut-off.
    ffp_raw = on_psi_file(ffprime_use) / dpsi_out
    ffp_code = ffp_raw * (0.5 - 0.5 * np.tanh((psi_file - psi_sep) / sig_sep))

    dens_path = os.path.join(args.outdir, "jorek_density")
    temp_path = os.path.join(args.outdir, "jorek_temperature")
    ffp_path = os.path.join(args.outdir, "jorek_ffprime")
    for path, arr in ((dens_path, rho_file),
                      (temp_path, p_file),
                      (ffp_path, ffp_code)):
        _write_profile(path, psi_file, arr)
    rep["outputs"].update(density=dens_path, temperature=temp_path, ffprime=ffp_path)
    rep["jorek_profiles"] = dict(
        psi_max=float(psi_file[-1]), n_ext=int(psi_file.size),
        density_axis=float(rho_file[0]), density_edge=float(rho_file[-1]),
        temperature_axis=float(p_file[0]), temperature_edge=float(p_file[-1]),
        ffprime_axis=float(ffp_code[0]), ffprime_edge=float(ffp_code[-1]),
    )

    if getattr(args, "verify_jorek", False):
        jver = FB.verify_wall_gs(out_g, g_ref=g, wall_poly=wall_poly_opt,
                                 jorek_files=rep["outputs"])
        rep["jorek_wall_verify"] = jver

    # ---------------------------------------------------- JOREK first-wall dPSI limits
    wall_for_limits = wall_poly_opt
    wall_src = "wall_file"
    if wall_for_limits is None and int(g.get("limitr", 0)) >= 4:
        wall_for_limits = np.column_stack([np.asarray(g["rlim"], dtype=float),
                                           np.asarray(g["zlim"], dtype=float)])
        wall_src = "eqdsk_limiter"
    if wall_for_limits is not None:
        wlim = FB.wall_dpsi_limits(
            R, Z, psi_grid, psi_ax_new, psi_bnd_new, wall_for_limits,
            axis_rz=(ax_r, ax_z), source=wall_src,
        )
        if wlim is not None:
            rep["wall_dpsi_limits"] = wlim

    # ---------------------------------------------------------------- report
    _write_report(args.outdir, rep)
    with open(os.path.join(args.outdir, "rebuild.json"), "w", encoding="utf-8") as fh:
        json.dump(rep, fh, indent=2, default=float)

    print("=" * 86)
    print("REBUILD COMPLETE  ->", args.outdir)
    print("=" * 86)
    print(f"  Ip        {ip_out/1e6:+.4f} MA      (reference {ip_ref:+.4f})")
    print(f"  Delta_psi ratio {dpsi_out/dpsi_ref:.6f}"
          f"   psi_ax {psi_ax_new:+.6e}  (ref {psi_ax_ref:+.6e})")
    print(f"  residual  {out['residual_rel']:.3e}    iters {out['iters']}"
          f"    k_FF' {k:+.6f}    mode {ff_mode}/{ext_mode}")
    print(f"  psi map vs reference: rms {rep['grid_map']['rms_vs_reference']:.3e}"
          f"  max {rep['grid_map']['max_vs_reference']:.3e}")
    if fb_res is not None:
        for tag, dm in fb_res["xpoint_drift_mm"].items():
            print(f"  eqdsk X-{tag:<5s} drift  dR={dm['dR_mm']:+.3f} mm  dZ={dm['dZ_mm']:+.3f} mm"
                  f"  |d|={dm['dist_mm']:.3f} mm")
        for k_s, sm in enumerate(fb_res["strike_drift_mm"], 1):
            print(f"  strike #{k_s} ({sm['new'][0]:.4f},{sm['new'][1]:+.4f})"
                  f"  drift |d|={sm['dist_mm']:.2f} mm")
        print(f"  LCFS rms  {fb_res['lcfs_rms_mm']:.2f} mm   legs rms {fb_res['leg_rms_mm']:.2f} mm"
              f"   max|dI_PF| {fb_res['max_coil_kA']:.1f} kA")
    if "jorek_wall_verify" in rep:
        for tag, dm in rep["jorek_wall_verify"]["drift_vs_ref_mm"].items():
            print(f"  JOREK X-{tag:<5s} drift  dR={dm['dR_mm']:+.3f} mm  dZ={dm['dZ_mm']:+.3f} mm"
                  f"  |d|={dm['dist_mm']:.3f} mm")
    if "wall_dpsi_limits" in rep:
        wl = rep["wall_dpsi_limits"]
        parts = []
        for k_w, lbl in (("inner", "dPSI_inner"), ("outer", "dPSI_outer"),
                         ("sol", "dPSI_open"), ("private_lower", "dPSI_private"),
                         ("private_upper", "dPSI_up_priv")):
            if k_w in wl:
                item = wl[k_w]
                parts.append(f"{lbl}<{item['dpsi_max']:.5f} (rec {item['dpsi_recommended']:.5f})")
        if parts:
            print(f"  wall dPSI [{wl['source']}, {wl['topology']}]: " + "  ".join(parts))
            print(f"  wall max psi_N = {wl['psi_n_wall_max']:.4f}"
                  f" at ({wl['psi_n_wall_max_rz'][0]:.3f}, {wl['psi_n_wall_max_rz'][1]:+.3f})")
    if qvals.size:
        print(f"  q0        {qvals[0]:.5f}      (ref {float(q_ref_tab[0]):.5f})"
              f"   max|dq| over 25 surfaces {np.abs(qvals-q_ref_at).max():.5f}")
    for w in rep.get("warnings", []):
        print("\n  WARNING:", w)
    return rep


def _axis_position(dom, psi):
    """(R, Z) of the magnetic axis: parabolic vertex of the node neighbourhood."""
    k = int(dom.free[np.argmin(psi[dom.free])])
    r0, z0 = dom.R[k], dom.Z[k]
    d2 = (dom.R - r0) ** 2 + (dom.Z - z0) ** 2
    idx = np.argsort(d2)[:12]
    A = np.column_stack([np.ones(idx.size), dom.R[idx] - r0, dom.Z[idx] - z0,
                         (dom.R[idx] - r0) ** 2,
                         (dom.R[idx] - r0) * (dom.Z[idx] - z0),
                         (dom.Z[idx] - z0) ** 2])
    coef, *_ = np.linalg.lstsq(A, psi[idx], rcond=None)
    H = np.array([[2 * coef[3], coef[4]], [coef[4], 2 * coef[5]]])
    b = -np.array([coef[1], coef[2]])
    try:
        sol = np.linalg.solve(H, b)
        if np.isfinite(sol).all() and np.abs(sol).max() < 0.03:
            return float(r0 + sol[0]), float(z0 + sol[1])
    except np.linalg.LinAlgError:
        pass
    return float(r0), float(z0)


def _write_profile(path, psi_n, values):
    """JOREK profile file: two free-format floats per line, psi_N then value.

    Matches eqdsk2jorek.f90:484/495/500 -- unformatted ``write(21,*)`` with two
    items, i.e. one record per line, shifted decimals.  Fixed %18.10e is close
    enough for Fortran's list-directed reader and is deterministic on the byte
    level, which helps the md5 comparison between runs.
    """
    with open(path, "w", encoding="utf-8") as fh:
        for x, v in zip(psi_n, values):
            fh.write("%18.10e %18.10e\n" % (float(x), float(v)))


def _write_report(outdir, rep):
    pa = rep["profiles"]
    so = rep["solve"]
    lines = []
    lines.append("# gsforge - run report\n")
    lines.append("## reference\n")
    rf = rep["reference"]
    lines.append(f"- file `{rf['path']}`, grid {rf['nr']} x {rf['nz']}")
    lines.append(f"- psi_ax {rf['psi_ax']:.6e}, psi_bnd {rf['psi_bnd']:.6e},"
                 f" Delta_psi {rf['dpsi']:.6e}")
    lines.append(f"- Ip {rf['ip_ma']:.4f} MA, q0 {rf['q0']:.5f}\n")
    lines.append("## domain (the LCFS contour, not a rectangle)\n")
    dm = rep["domain"]
    lines.append(f"- {dm['vertices']} contour vertices -> {dm['nodes']} nodes,"
                 f" {dm['triangles']} triangles, |Omega| {dm['area_m2']:.4f} m2")
    lines.append(f"- element size h {dm['h']:.4e} m (lc {dm['lc']})\n")
    lines.append("## target profiles\n")
    lines.append(f"- p(0) {pa['p_axis_kPa']:.3f} kPa, p(1) {pa['p_edge_kPa']:.4f} kPa")
    lines.append(f"- ne(0) {pa['ne_axis_m3']:.4e} m-3")
    lines.append(f"- Te(0) {pa['Te_axis_keV']:.3f} keV, Ti(0) {pa['Ti_axis_keV']:.3f} keV")
    lines.append(f"- p' range [{pa['pprime_min']:.4e}, {pa['pprime_max']:.4e}] Pa")
    lines.append(f"- FF' axis {pa['ffprime_axis']:.4e}, edge {pa['ffprime_edge']:.4e}")
    if pa.get("ffprime_axis_smooth", 0.0) > 0.0:
        raw_str = (f" (raw file axis {pa['ffprime_file_axis_raw']:.4e})"
                   if "ffprime_file_axis_raw" in pa else "")
        lines.append(f"- FF' axis smoothing psi_cut={pa['ffprime_axis_smooth']:.3f}:"
                     f" used axis {pa['ffprime_used_axis']:.4e}{raw_str}")
    lines.append(f"- FF' shape tilt {pa['ffprime_tilt']:+.3f} (linear in psi_N)\n")
    lines.append("## solve\n")
    lines.append(f"- iters {so['iters']}, change {so['change']:.3e},"
                 f" residual (rel) {so['residual_rel']:.3e}")
    lines.append(f"- psi_ax {so['psi_ax']:.6e}, psi_bnd {so['psi_bnd']:.6e},"
                 f" Delta_psi {so['dpsi']:.6e} (ratio to reference"
                 f" {so['dpsi_ratio']:.6f})")
    lines.append(f"- Ip {so['ip_ma']:+.4f} MA = p' part {so['ip_p_ma']:+.4f}"
                 f" + FF' part {so['ip_f_ma']:+.4f}")
    lines.append(f"- FF' scaling k {so['k_ffprime']:+.6f}\n")
    if rep.get("axis"):
        ax = rep["axis"]
        lines.append(f"- R_axis {ax['r']:.5f} m, Z_axis {ax['z']:+.5f} m"
                     f" (finite-element vertex estimate, written to rmaxis)\n")
    gm = rep["grid_map"]
    lines.append("## field agreement\n")
    lines.append(f"- exterior mode `{gm.get('mode', 'affine')}`")
    lines.append(f"- psi on the regular grid vs reference: rms"
                 f" {gm['rms_vs_reference']:.3e}, max {gm['max_vs_reference']:.3e}"
                 f" (units of Delta_psi_ref)\n")
    if rep.get("free_boundary"):
        fb = rep["free_boundary"]
        lines.append("## free-boundary X-point & separatrix anchors\n")
        for tag, dm in fb.get("xpoint_drift_mm", {}).items():
            lines.append(f"- eqdsk X-{tag}: dR {dm['dR_mm']:+.3f} mm, dZ {dm['dZ_mm']:+.3f} mm,"
                         f" |d| = {dm['dist_mm']:.3f} mm")
        for k_s, sm in enumerate(fb.get("strike_drift_mm", []), 1):
            lines.append(f"- strike #{k_s}: ref ({sm['ref'][0]:.4f}, {sm['ref'][1]:+.4f})"
                         f" -> new ({sm['new'][0]:.4f}, {sm['new'][1]:+.4f}),"
                         f" |d| = {sm['dist_mm']:.2f} mm")
        lines.append(f"- LCFS normal rms {fb['lcfs_rms_mm']:.2f} mm,"
                     f" divertor legs rms {fb['leg_rms_mm']:.2f} mm,"
                     f" max |dI_PF| {fb['max_coil_kA']:.1f} kA")
        if fb.get("updown_asym") is not None:
            lines.append(f"- up-down asymmetry max|psi(Z)-psi(-Z)|/dpsi = {fb['updown_asym']:.2e}\n")
        else:
            lines.append("")
    if rep.get("jorek_wall_verify"):
        jv = rep["jorek_wall_verify"]
        lines.append("## independent JOREK wall-GS verification\n")
        for tag, dm in jv.get("drift_vs_ref_mm", {}).items():
            lines.append(f"- post-JOREK X-{tag}: dR {dm['dR_mm']:+.3f} mm, dZ {dm['dZ_mm']:+.3f} mm,"
                         f" |d| = {dm['dist_mm']:.3f} mm")
        if jv.get("x_psi_n_diff") is not None:
            lines.append(f"- |psi_N(X_up) - psi_N(X_lo)| = {jv['x_psi_n_diff']:.2e}\n")
        else:
            lines.append("")
    if rep.get("wall_dpsi_limits"):
        wl = rep["wall_dpsi_limits"]
        lines.append(f"## JOREK first-wall dPSI safety limits (`{wl['source']}`, {wl['topology']})\n")
        for k_w, lbl in (("inner", "dPSI_inner"), ("outer", "dPSI_outer"),
                         ("sol", "dPSI_open"), ("private_lower", "dPSI_private"),
                         ("private_upper", "dPSI_up_priv")):
            if k_w in wl:
                item = wl[k_w]
                rz = item["limit_rz"]
                lines.append(
                    f"- `{lbl}` < **{item['dpsi_max']:.5f}** (recommended <= `{item['dpsi_recommended']:.5f}`)"
                    f" -- limiting wall point ({rz[0]:.4f}, {rz[1]:+.4f}) at psi_N = {item['psi_n_limit']:.5f}"
                )
        wmax_rz = wl["psi_n_wall_max_rz"]
        lines.append(f"- max wall psi_N = {wl['psi_n_wall_max']:.5f}"
                     f" at ({wmax_rz[0]:.4f}, {wmax_rz[1]:+.4f})\n")
    qq = rep["q"]
    if qq["q0"] is not None:
        lines.append("## safety factor\n")
        lines.append(f"- q0 {qq['q0']:.5f} (reference {rf['q0']:.5f})")
        lines.append(f"- F anchor `{qq.get('f_anchor', 'axis')}`:"
                     f" F(0) = {qq.get('f_axis', 0.0):.6f}, F(1) = {qq.get('f_edge', 0.0):.6f}")
        lines.append(f"- max |q - q_ref| over {len(qq['q'])} surfaces:"
                     f" {qq['max_abs_diff']:.5f}\n")
    if rep.get("warnings"):
        lines.append("## warnings\n")
        for w in rep["warnings"]:
            lines.append(f"- {w}")
        lines.append("")
    with open(os.path.join(outdir, "rebuild_report.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))


if __name__ == "__main__":
    main()
