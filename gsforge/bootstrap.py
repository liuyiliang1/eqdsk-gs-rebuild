# -*- coding: utf-8 -*-
"""Sauter bootstrap current, ported from JOREK's own implementation.

Source of truth
---------------
``models/mod_bootstrap_functions.f90``, subroutine ``bootstrap_current`` -- the
main formula from Sauter, Angioni & Lin-Liu, Phys. Plasmas 6 (1999) 2834, with
the erratum Phys. Plasmas 9 (2002) 5140.  The coefficient
block (``L31`` / ``L34`` / ``L32`` / ``alpha``) is reproduced term by term below,
so a transcription error shows up as a number that differs from the Fortran
rather than as a plausible-looking profile.

Two variants, and the difference is deliberate:

``variant="standard"`` (default)
    Sauter's own geometry: the *local* inverse aspect ratio ``eps(psi_N)``, the
    *local* ``F(psi_N) = R*B_phi`` and no filter at the magnetic axis.  This is
    the variant to quote in a paper, and the one that does not amplify
    short-wavelength structure in ``ft`` / ``q``.

``variant="jorek"``
    Exactly what ``bootstrap_current`` does: ``eps = minRad / R_axis`` (one
    constant for every surface), ``II = F0`` (also constant), the
    ``tanh(1.01, 0.005)`` edge cutoff, the 5 %-of-axis-radius X-point cutoff
    around each X point, and the hard ``bootstrap_psin_cutoff`` zeroing.
    Use this when the output must agree with JOREK's ``Jb_0`` -- i.e. when
    building the initial state of a run, because JOREK subtracts *its own*
    ``Jb_0`` from the total current.

Units
-----
Two functions live here and they deliberately use *different* unit systems.

``bootstrap_current`` (the port) takes JOREK code units exactly as the Fortran
does: ``rho`` normalised by ``n_norm`` (axis = 1 by construction), ``T`` in
code units (a single-temperature model600 run passes ``T/2`` to each species),
``psi`` and its ``(R, Z)`` gradients in code units, ``B`` normalised by the axis
field.  The returned ``Jb`` is in code units of toroidal current density -- the
same units as the ``j`` the GS solver produces.

``sauter_bootstrap`` (the diagnostic used by this package) is pure SI:
``psi`` in Wb/rad, ``R``/``Z`` in m, ``ne`` in m^-3, ``Te``/``Ti`` in eV,
``F`` in T.m, ``dA/dpsi`` in m^2/(Wb/rad), gradients per Wb/rad.  It returns
``<j.B>`` in A.T/m^2 and ``I_bs`` in MA.
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import PchipInterpolator, RectBivariateSpline

from .const import E_CHARGE, MU0
from .contour import contour_path

__all__ = [
    "L31", "L34", "L32", "alpha_bs", "ip_sign",
    "bootstrap_current", "sauter_bootstrap", "calc_jbs",
    "sauter_sigma_neo", "flux_surface_metrics",
]

# Pre-factors of the two collisionality sums (models/mod_bootstrap_functions.f90).
_NUI = 4.900e-18
_NUE = 6.921e-18

# Sauter 1999 eq. (4).  The four sums share one shape; the arguments of the
# ``1 + a(1 - b f_t) sqrt(nu) + c(1 - d f_t) nu / Zeff^e`` denominator differ.
def _denom(ft, nue, zeff, a, b, c, d, e):
    return 1.0 + a * (1.0 - b * ft) * np.sqrt(nue) + c * (1.0 - d * ft) * nue / (zeff ** e)


def L31(ft, nue, zeff=1.0):
    """``L31``: density-gradient drive."""
    X = ft / _denom(ft, nue, zeff, a=1.0, b=0.1, c=0.5, d=1.0, e=1.0)
    return (1.0 + 1.4 / (zeff + 1.0)) * X - (1.9 / (zeff + 1.0)) * X ** 2 \
        + (0.3 / (zeff + 1.0)) * X ** 3 + (0.2 / (zeff + 1.0)) * X ** 4


def L34(ft, nue, zeff=1.0):
    """``L34``: ion-temperature-gradient drive (multiplied by ``alpha``)."""
    X = ft / _denom(ft, nue, zeff, a=1.0, b=0.1, c=0.5, d=0.5, e=1.0)
    return (1.0 + 1.4 / (zeff + 1.0)) * X - (1.9 / (zeff + 1.0)) * X ** 2 \
        + (0.3 / (zeff + 1.0)) * X ** 3 + (0.2 / (zeff + 1.0)) * X ** 4


def L32(ft, nue, zeff=1.0):
    """``L32``: electron-temperature-gradient drive, as ``F32_ee + F32_ei``."""
    Xee = ft / _denom(ft, nue, zeff, a=0.26, b=1.0, c=0.18, d=0.37, e=0.5)
    f32_ee = (0.05 + 0.62 * zeff) / (zeff * (1.0 + 0.44 * zeff)) * (Xee - Xee ** 4) \
        + 1.0 / (1.0 + 0.22 * zeff) * (Xee ** 2 - Xee ** 4 - 1.2 * (Xee ** 3 - Xee ** 4)) \
        + 1.2 / (1.0 + 0.5 * zeff) * Xee ** 4

    # The ion piece carries its own denominator: note (1 + 0.6 f_t) and (1 + Zeff).
    Xei = ft / (1.0 + (1.0 + 0.6 * ft) * np.sqrt(nue)
                + 0.85 * (1.0 - 0.37 * ft) * nue * (1.0 + zeff))
    f32_ei = -(0.56 + 1.93 * zeff) / (zeff * (1.0 + 0.44 * zeff)) * (Xei - Xei ** 4) \
        + 4.95 / (1.0 + 2.48 * zeff) * (Xei ** 2 - Xei ** 4 - 0.55 * (Xei ** 3 - Xei ** 4)) \
        - 1.2 / (1.0 + 0.5 * zeff) * Xei ** 4
    return f32_ee + f32_ei


def alpha_bs(ft, nui):
    """``alpha``: the ``(1 - f_t)``-weighted ion-collisionality correction."""
    alpha0 = -1.17 * (1.0 - ft) / (1.0 - 0.22 * ft - 0.19 * ft ** 2)
    return ((alpha0 + 0.25 * (1.0 - ft ** 2) * np.sqrt(nui)) / (1.0 + 0.5 * np.sqrt(nui))
            + 0.315 * nui ** 2 * ft ** 6) / (1.0 + 0.15 * nui ** 2 * ft ** 6)


def ip_sign(psi_bnd, psi_axis):
    """``+1`` when ``psi`` increases outwards (the usual JOREK convention)."""
    return 1.0 if (psi_bnd - psi_axis) >= 0.0 else -1.0


def bootstrap_current(R, Z, psi_norm, ps0_x, ps0_y, rho0, rho_x, rho_y,
                      Ti0, Ti0_x, Ti0_y, Te0, Te0_x, Te0_y, q, ft, B_average,
                      F0, R_axis, minRad, psi_axis, psi_bnd, central_density,
                      *, Z_axis=0.0, F_local=None, eps_local=None, xpoint=False,
                      R_xpoint=None, Z_xpoint=None, xcase=None,
                      bootstrap_psin_cutoff=np.inf, variant="standard",
                      zeff=1.0):
    """Bootstrap current density at one point, in JOREK code units.

    The arguments mirror ``bootstrap_current`` one-to-one; pointwise arguments
    are scalars or broadcastable arrays.  ``ps0`` (the flux value itself) is
    not needed by the current -- the gradients are -- so it is not a parameter.

    ``variant="standard"`` uses ``eps_local`` and ``F_local`` when supplied and
    otherwise falls back to JOREK's constant ``minRad / R_axis`` and ``F0``;
    ``variant="jorek"`` always uses the constants, plus the X-point cutoff and
    the hard ``bootstrap_psin_cutoff`` zeroing.
    """
    if np.any(np.asarray(central_density) < 1e-6):
        raise ValueError("central_density is required for a bootstrap current")

    # JOREK's "if it looks like 1e19 it is already normalised" quirk
    rho_norm = central_density * 1e20 if central_density < 1e17 else central_density

    rho = np.asarray(rho0, float) * rho_norm
    rho_x = np.asarray(rho_x, float) * rho_norm
    rho_y = np.asarray(rho_y, float) * rho_norm

    # temperatures: code units -> J -> eV
    Ti = np.asarray(Ti0, float) / (MU0 * rho_norm)
    Te = np.asarray(Te0, float) / (MU0 * rho_norm)
    Ti_eV = np.maximum(Ti / E_CHARGE, 1e-3)
    Te_eV = np.maximum(Te / E_CHARGE, 1e-3)
    Ti_x = np.asarray(Ti0_x, float) / (MU0 * rho_norm)
    Ti_y = np.asarray(Ti0_y, float) / (MU0 * rho_norm)
    Te_x = np.asarray(Te0_x, float) / (MU0 * rho_norm)
    Te_y = np.asarray(Te0_y, float) / (MU0 * rho_norm)

    T = Ti + Te
    Pe = rho * Te
    P = rho * T

    psi_n = np.maximum(np.asarray(psi_norm, float), 1e-10)
    gx, gy = np.asarray(ps0_x, float), np.asarray(ps0_y, float)
    grad2 = np.maximum(gx * gx + gy * gy, 1e-20)

    dTi_dpsi = (Ti_x * gx + Ti_y * gy) / grad2
    dTe_dpsi = (Te_x * gx + Te_y * gy) / grad2
    drho_dpsi = (rho_x * gx + rho_y * gy) / grad2
    dP_dpsi = rho * (dTi_dpsi + dTe_dpsi) + drho_dpsi * T

    if variant == "jorek":
        eps = np.maximum(np.asarray(minRad, float), 1e-6) / R_axis
    else:
        eps = np.asarray(eps_local, float) if eps_local is not None \
            else np.maximum(np.asarray(minRad, float), 1e-6) / R_axis

    Rpe = Pe / P
    lnAi = 30.0 - np.log(zeff ** 3 * np.sqrt(rho) / Ti_eV ** 1.5)
    lnAe = 31.3 - np.log(np.sqrt(rho) / Te_eV)

    Nui = _NUI * np.abs(q) * R_axis * rho * zeff ** 4 * np.abs(lnAi) / (Ti_eV ** 2 * eps ** 1.5)
    Nue = _NUE * np.abs(q) * R_axis * rho * zeff * np.abs(lnAe) / (Te_eV ** 2 * eps ** 1.5)

    if variant == "jorek" or F_local is None:
        II = F0
    else:
        II = np.asarray(F_local, float)

    a31 = L31(ft, Nue, zeff)
    a34 = L34(ft, Nue, zeff)
    a32 = L32(ft, Nue, zeff)
    alpha = alpha_bs(ft, Nui)

    Jb = -II * Pe * (a31 * dP_dpsi / Pe + a32 * dTe_dpsi / Te
                     + a34 * alpha * (1.0 - Rpe) / Rpe * dTi_dpsi / Ti)

    # denormalise, and convert Sauter's <j B> into a current density
    Jb = -np.asarray(R, float) * Jb * MU0 / B_average

    # project the parallel current onto phi
    B_phi = np.abs(F0 / np.asarray(R, float))
    B_tot = np.sqrt((F0 / np.asarray(R, float)) ** 2
                    + (np.sqrt(grad2) / np.asarray(R, float)) ** 2)
    Jb = Jb * B_phi / B_tot

    # the sign follows the plasma current
    Jb = np.abs(Jb) * ip_sign(psi_bnd, psi_axis)

    # no bootstrap outside the plasma (tanh at psi_N = 1.01, width 0.005)
    Jb = Jb * (0.5 - 0.5 * np.tanh((psi_n - 1.01) / 0.005))

    if variant == "jorek" and xpoint and R_xpoint is not None and Z_xpoint is not None:
        for k in range(2):
            if xcase in ("upper", "UPPER_XPOINT") and k == 0:
                continue
            if xcase in ("lower", "LOWER_XPOINT") and k == 1:
                continue
            dxa = np.hypot(R_xpoint[k] - R_axis, Z_xpoint[k] - Z_axis)
            dist = np.hypot(np.asarray(R, float) - R_xpoint[k], np.asarray(Z, float) - Z_xpoint[k])
            Jb = Jb * (0.5 - 0.5 * np.tanh(-(dist - 0.05 * dxa) / 0.01))
    if variant == "jorek" and np.isfinite(bootstrap_psin_cutoff):
        Jb = np.where(psi_n > bootstrap_psin_cutoff, 0.0, Jb)

    return Jb


def sauter_bootstrap(psi_n, dpsi_phys, dP_dpsi, dTe_dpsi, dTi_dpsi,
                     ne, Te_eV, Ti_eV, geom, zeff=1.0):
    """Sauter (1999) bootstrap current on flux surfaces, **all SI**.

    The algebra is the standard Sauter et al. 1999 form (plus the 2002 erratum),
    and the four coefficients come from this module's own port -- ``L31``,
    ``L32``, ``L34``, ``alpha_bs`` -- which rung 10 pins against JOREK's
    compiled Fortran to 4e-16.  Unlike :func:`bootstrap_current`, nothing here
    passes through a code unit: lengths are metres, fields tesla, flux Wb/rad.

    Parameters
    ----------
    psi_n : ndarray
        Normalised flux label, ``0`` at the axis.
    dP_dpsi, dTe_dpsi, dTi_dpsi : ndarray
        Derivatives with respect to psi [Wb/rad]: total pressure in Pa,
        electron and ion *temperature energy* in **joules** (NOT eV -- the fits
        form dimensionless log-gradients against the joule temperatures, so
        multiply an eV-per-flux gradient by the elementary charge).  They point
        outward when psi_bnd > psi_axis.
    ne : ndarray
        Electron density [m^-3].
    Te_eV, Ti_eV : ndarray
        Electron and ion temperature [eV].
    geom : dict
        Flux-surface quantities on ``psi_n``, all SI:

        ``F``       ``R*B_phi`` [T m]
        ``B_avg``   ``<B>``, surface average [T]
        ``B2_avg``  ``<B^2>`` [T^2]
        ``invR_A``  ``<1/R>``, area average [1/m]
        ``R0_geom`` major radius [m]
        ``q``       safety factor [-]
        ``ft``      trapped fraction [-]
        ``eps``     local inverse aspect ratio [-]
        ``dA_dpsi`` poloidal cross-section area derivative [m^2 per (Wb/rad)]
    zeff : float
        Effective charge.  JOREK hard-codes ``1`` in the Sauter fit.

    Returns
    -------
    dict
        ``jB``      ``<j_bs . B>`` [A T m^-2]
        ``j_tor``   toroidal current density [A m^-2]
        ``ip_MA``   integral of ``j_tor`` over the cross-section [MA]
        ``L31``, ``L32``, ``L34``, ``alpha``  coefficients
        ``Nue``, ``Nui``  collisionalities
        ``ft``, ``eps``   inputs echoed back
    """
    psi_n = np.atleast_1d(np.asarray(psi_n, dtype=float))
    ne = np.maximum(np.atleast_1d(np.asarray(ne, dtype=float)), 1e16)
    Te_eV = np.maximum(np.atleast_1d(np.asarray(Te_eV, dtype=float)), 1e-3)
    Ti_eV = np.maximum(np.atleast_1d(np.asarray(Ti_eV, dtype=float)), 1e-3)
    Te_J = Te_eV * E_CHARGE
    Ti_J = Ti_eV * E_CHARGE

    Pe = ne * Te_J
    Pi = ne * Ti_J
    P = Pe + Pi
    Rpe = Pe / P

    dP_dpsi = np.atleast_1d(np.asarray(dP_dpsi, dtype=float))
    dTe_dpsi = np.atleast_1d(np.asarray(dTe_dpsi, dtype=float))
    dTi_dpsi = np.atleast_1d(np.asarray(dTi_dpsi, dtype=float))

    q = np.maximum(np.atleast_1d(np.asarray(geom["q"], dtype=float)), 0.5)
    ft = np.atleast_1d(np.asarray(geom["ft"], dtype=float))
    # ``F`` is kept SIGNED: ``F = R*B_phi``, so reversing the toroidal field
    # reverses both B_phi and the parallel current, and j_tor must stay the same
    # -- see the sign-invariance assertion in rung 10.  Note that JOREK's own
    # ``bootstrap_current`` force-normalises ``Jb = |Jb| * sign(psi_bnd-psi_axis)``
    # at the end; that belongs to the source term, not to this diagnostic.
    F = np.atleast_1d(np.asarray(geom["F"], dtype=float))
    R0 = np.atleast_1d(np.asarray(geom["R0_geom"], dtype=float))
    # eps enters Nue/Nui as eps**1.5 in a denominator: the analytic axis limit
    # (eps -> 0) would turn the collisionality into inf and then NaN in the
    # L31/L32/L34 sums, so clamp it exactly as the metrics helper does.
    eps = np.maximum(np.atleast_1d(np.asarray(geom["eps"], dtype=float)), 1e-4)
    B_avg = np.atleast_1d(np.asarray(geom["B_avg"], dtype=float))
    B2_avg = np.atleast_1d(np.asarray(geom["B2_avg"], dtype=float))
    invR_A = np.atleast_1d(np.asarray(geom["invR_A"], dtype=float))
    dA_dpsi = np.atleast_1d(np.asarray(geom["dA_dpsi"], dtype=float))

    Z = float(zeff)
    lnAe = 31.3 - np.log(np.sqrt(ne) / Te_eV)
    lnAi = 30.0 - np.log((Z ** 3) * np.sqrt(ne) / (Ti_eV ** 1.5))

    Nue = 6.921e-18 * q * R0 * ne * Z * np.abs(lnAe) / ((Te_eV ** 2) * eps ** 1.5)
    Nui = 4.900e-18 * q * R0 * ne * (Z ** 4) * np.abs(lnAi) / ((Ti_eV ** 2) * eps ** 1.5)

    l31 = L31(ft, Nue, Z)
    l34 = L34(ft, Nue, Z)
    l32 = L32(ft, Nue, Z)
    alpha = alpha_bs(ft, Nui)

    # The temperature LOG-gradients are dimensionless: (dT/dpsi) and T must be
    # in the SAME unit.  ``Te_J``/``Ti_J`` are the joule values, so the caller
    # must supply dTe_dpsi/dTi_dpsi in J per (Wb/rad) -- not eV.  Rung 10 pins
    # this against JOREK's compiled Fortran, whose code units are consistent.
    jB = -F * Pe * (
        l31 * (dP_dpsi / Pe)
        + l32 * (dTe_dpsi / Te_J)
        + l34 * alpha * ((1.0 - Rpe) / Rpe) * (dTi_dpsi / Ti_J)
    )
    jB[0] = 0.0

    # <j_bs.B> -> j_phi: for an axisymmetric field, j_phi = F/(<B^2> <1/R>) ...
    # the Sauter paper expresses it as <j.B>/<B^2> times F and the 1/R weight.
    j_tor = (F * invR_A / B2_avg) * jB

    dpsi_abs = abs(float(dpsi_phys))
    ip_MA = float(np.trapezoid(j_tor * dA_dpsi * dpsi_abs, psi_n)) / 1e6

    return dict(jB=jB, j_tor=j_tor, ip_MA=ip_MA, L31=l31, L32=l32, L34=l34,
                alpha=alpha, Nue=Nue, Nui=Nui, ft=ft, eps=eps,
                j_parallel=jB / B_avg)

def calc_jbs(psi_norm, profiles, R, Z=None, **kwargs):
    """``bootstrap_current`` with dict-valued profiles.

    A thin convenience wrapper so callers do not have to spell out every
    ``rho_x`` / ``Ti0_y`` slot: it forwards the seven profile arrays (and their
    (R, Z) gradients) from a mapping and passes everything else straight
    through.

    Parameters
    ----------
    psi_norm : ndarray
        Normalised flux label, ``psi/psi_bnd`` (JOREK's convention, 1 on the
        boundary).
    profiles : dict
        Required keys ``rho, rho_x, rho_y, Ti, Ti_x, Ti_y, Te, Te_x, Te_y``;
        optional ``q, ft, B_average, F_local, eps_local``.  Any of the optional
        keys given in ``profiles`` is overridden by an explicit keyword.
    R, Z : ndarray
        Cylindrical coordinates in code units.
    kwargs
        Everything else :func:`bootstrap_current` accepts.

    Returns
    -------
    ndarray
        ``Jb`` in code units of toroidal current density.
    """
    R = np.asarray(R, dtype=float)
    Z = np.zeros_like(R) if Z is None else np.asarray(Z, dtype=float)
    merged = dict(profiles)
    merged.update(kwargs)

    required = ("rho", "rho_x", "rho_y", "Ti", "Ti_x", "Ti_y",
                "Te", "Te_x", "Te_y")
    missing = [k for k in required if k not in merged]
    if missing:
        raise KeyError("calc_jbs: profiles is missing " + ", ".join(missing))

    slots = dict(
        R=R, Z=Z, psi_norm=np.asarray(psi_norm, dtype=float),
        rho0=merged["rho"], rho_x=merged["rho_x"], rho_y=merged["rho_y"],
        Ti0=merged["Ti"], Ti0_x=merged["Ti_x"], Ti0_y=merged["Ti_y"],
        Te0=merged["Te"], Te0_x=merged["Te_x"], Te0_y=merged["Te_y"],
    )
    # the psi gradient is geometric input, not a profile: accept both spellings
    for alias, target in (("ps_x", "ps0_x"), ("ps_y", "ps0_y"),
                          ("ps0_x", "ps0_x"), ("ps0_y", "ps0_y")):
        if alias in merged:
            slots[target] = merged.pop(alias)
    for name in ("ps0_x", "ps0_y"):
        if name not in slots:
            raise KeyError(
                "calc_jbs: %s is missing; pass the |grad psi| components, e.g. "
                "profiles={'ps_x': <|grad psi|>, 'ps_y': 0.0}" % name)
    for opt in ("q", "ft", "B_average", "F_local", "eps_local"):
        if opt in merged:
            slots[opt] = merged.pop(opt)
    for key in required:
        merged.pop(key, None)
    slots.update(merged)
    return bootstrap_current(**slots)


def sauter_sigma_neo(psi_n, ne, Te_eV, geom, zeff=1.0):
    r"""Sauter (1999) Eq. (18) neoclassical electrical conductivity, SI [S/m].

    ``sigma_neo = sigma_Spitzer * (1 - (1 + 0.36/Z)*X + (0.59/Z)*X^2
    - (0.23/Z)*X^3)`` with ``X = f_t / (1 + (0.55 - 0.1 f_t) sqrt(Nue)
    + 0.45 (1 - f_t) Nue / Z^1.5)``, where ``sigma_Spitzer`` uses the
    ``N_Z = 0.58 + 0.74/(0.76 + Z)`` correction (Eq. 18b).

    Inputs follow :func:`sauter_bootstrap`: ``ne`` in m^-3, ``Te`` in eV,
    ``geom`` with ``q``, ``ft``, ``eps`` and ``R0_geom`` in SI.
    """
    psi_n = np.asarray(psi_n, dtype=float)
    ne = np.maximum(np.asarray(ne, dtype=float), 1e16)
    Te_eV = np.maximum(np.asarray(Te_eV, dtype=float), 1e-3)
    Z = float(zeff)

    lnAe = 31.3 - np.log(np.sqrt(ne) / Te_eV)
    NZ = 0.58 + 0.74 / (0.76 + Z)
    sigma_sptz = 1.9012e4 * Te_eV ** 1.5 / (Z * NZ * np.abs(lnAe))

    q = np.maximum(np.asarray(geom["q"], dtype=float), 0.5)
    ft = np.asarray(geom["ft"], dtype=float)
    R0 = np.asarray(geom["R0_geom"], dtype=float)
    eps = np.maximum(np.asarray(geom["eps"], dtype=float), 1e-4)
    Nue = 6.921e-18 * q * R0 * ne * Z * np.abs(lnAe) / (Te_eV ** 2 * eps ** 1.5)

    X = ft / (1.0 + (0.55 - 0.1 * ft) * np.sqrt(Nue)
              + 0.45 * (1.0 - ft) * Nue / Z ** 1.5)
    ratio = 1.0 - (1.0 + 0.36 / Z) * X + (0.59 / Z) * X ** 2 - (0.23 / Z) * X ** 3
    ratio = np.clip(ratio, 0.05, 1.0)
    return sigma_sptz * ratio


def flux_surface_metrics(levels, R, Z, psi_grid, psi_axis, psi_bnd,
                         F_of_xn, q_of_xn=None, n_lam=100, R_ax=None):
    """Exact flux-surface averages from a gridded flux function.

    Every average here is a *contour* integral with the physical weight
    ``dl/|grad psi|`` (2D, per unit area) or ``dl/Bp = R dl/|grad psi|``
    (3D, per unit volume), never a pixel/bin average -- binning the grid is what
    overshoots the LCFS area by tens of percent and injects noise into <R>.

    Parameters
    ----------
    levels : ndarray
        Normalised flux labels to sample, ``0`` at the axis, ``1`` at the LCFS.
    R, Z : ndarray
        1D grid axes in m.
    psi_grid : ndarray, shape ``(Z.size, R.size)``
        Poloidal flux on that grid, same units as ``psi_axis``/``psi_bnd``.
    psi_axis, psi_bnd : float
        Flux values at the magnetic axis and the LCFS.
    F_of_xn, q_of_xn : ndarray, optional
        ``F = R*B_phi`` / ``q`` sampled on ``xn = linspace(0, 1, N)``; they are
        interpolated with a monotone cubic. ``q_of_xn`` is optional -- omit it
        and ``q_eq`` comes back as NaN; ``q_calc`` never needs it.
    n_lam : int
        Quadrature points in pitch angle for the trapped fraction.

    Returns
    -------
    dict
        Arrays over ``levels``: ``psi_n``, ``F``, ``q_eq``, ``q_calc``, ``ft``,
        ``eps``, ``R0_geom``, ``B_avg``, ``B2_avg``, ``invR2_V``, ``R_A``,
        ``invR_A``, ``dV_dpsi``, ``dA_dpsi``; plus scalars ``a_lcfs``, ``R_ax``.
    """
    R = np.asarray(R, dtype=float)
    Z = np.asarray(Z, dtype=float)
    psi = np.asarray(psi_grid, dtype=float)
    levels = np.asarray(levels, dtype=float)
    if psi.shape != (Z.size, R.size):
        raise ValueError("psi_grid must be shaped (Z.size, R.size), got %r" % (psi.shape,))

    dpsi = float(psi_bnd) - float(psi_axis)
    xn_src = np.linspace(0.0, 1.0, np.asarray(F_of_xn, dtype=float).size)
    Fs = PchipInterpolator(xn_src, np.asarray(F_of_xn, float), extrapolate=True)
    qs = (None if q_of_xn is None
          else PchipInterpolator(xn_src, np.asarray(q_of_xn, float), extrapolate=True))

    spl = RectBivariateSpline(Z, R, psi, kx=3, ky=3, s=0)
    lam_grid = np.linspace(0.0, 1.0, int(n_lam))[:-1]
    dlam = 1.0 / float(int(n_lam) - 1)

    names = ("F", "q_eq", "q_calc", "eps", "R0_geom", "B_avg", "B2_avg",
             "invR2_V", "R_A", "invR_A", "dV_dpsi", "dA_dpsi", "R_in", "R_out")
    out = {k: np.full(levels.size, np.nan) for k in names}
    out["psi_n"] = levels.copy()
    out["ft"] = np.zeros(levels.size)

    lc = contour_path(R, Z, psi, float(psi_axis) + 0.999 * dpsi)
    if R_ax is None:
        # fall back to the grid column whose minimum is closest to the axis flux
        R_ax = float(R[int(np.argmin(np.abs(psi - float(psi_axis)).min(axis=0)))])
    R_ax = float(R_ax)
    out["a_lcfs"] = float(lc[:, 0].max() - R_ax) if lc is not None else np.nan

    for i, lv in enumerate(levels):
        F_val = float(Fs(lv))
        out["F"][i] = F_val
        if qs is not None:
            out["q_eq"][i] = abs(float(qs(lv)))

        if lv <= 0.0:
            # analytic axis limit: the lv = 0 "surface" degenerates to a point
            out["R_A"][i] = R_ax
            out["invR_A"][i] = 1.0 / R_ax
            out["invR2_V"][i] = 1.0 / (R_ax * R_ax)
            out["R0_geom"][i] = R_ax
            out["B_avg"][i] = abs(F_val) / R_ax
            out["B2_avg"][i] = (F_val / R_ax) ** 2
            out["eps"][i] = 0.0
            out["R_in"][i] = R_ax
            out["R_out"][i] = R_ax
            continue

        poly = contour_path(R, Z, psi, float(psi_axis) + np.clip(lv, 0.005, 0.998) * dpsi)
        if poly is None or poly.shape[0] < 6:
            continue
        pts = poly[:-1] if np.allclose(poly[0], poly[-1]) else poly
        pr, pz = pts[:, 0], pts[:, 1]
        r_mid = 0.5 * (pr + np.roll(pr, -1))
        z_mid = 0.5 * (pz + np.roll(pz, -1))
        dl = np.hypot(np.roll(pr, -1) - pr, np.roll(pz, -1) - pz)
        dpsi_dR = spl(z_mid, r_mid, dx=0, dy=1, grid=False).ravel()
        dpsi_dZ = spl(z_mid, r_mid, dx=1, dy=0, grid=False).ravel()
        gpsi = np.maximum(np.hypot(dpsi_dR, dpsi_dZ), 1e-12)

        Bp = gpsi / r_mid
        Btot = np.hypot(F_val / r_mid, Bp)
        h = Btot / float(Btot.max())

        wV = dl / Bp                       # dl/Bp  -> per unit volume
        wA = dl / gpsi                     # dl/|grad psi| -> per unit area
        W_V = float(wV.sum())
        W_A = float(wA.sum())

        out["dV_dpsi"][i] = 2.0 * np.pi * W_V
        out["dA_dpsi"][i] = W_A
        out["B_avg"][i] = float(np.sum(Btot * wV) / W_V)
        out["B2_avg"][i] = float(np.sum(Btot ** 2 * wV) / W_V)
        out["invR2_V"][i] = float(np.sum(wV / r_mid ** 2) / W_V)
        out["q_calc"][i] = abs(F_val) / (2.0 * np.pi) * float(np.sum(wV / r_mid ** 2))
        out["R_A"][i] = float(np.sum(r_mid * wA) / W_A)
        out["invR_A"][i] = float(np.sum(wA / r_mid) / W_A)

        h2_avg = float(np.sum(h ** 2 * wV) / W_V)
        sq = np.sqrt(np.maximum(1.0 - lam_grid[:, None] * h[None, :], 1e-15))
        denom = (sq @ wV) / W_V
        ft_int = float(np.sum(lam_grid * dlam / denom))
        ft_val = min(1.0, max(0.0, 1.0 - 0.75 * h2_avg * ft_int))
        out["ft"][i] = 0.0 if lv <= 0.0 else ft_val

        rmin, rmax = float(pr.min()), float(pr.max())
        out["R_in"][i] = rmin
        out["R_out"][i] = rmax
        out["R0_geom"][i] = 0.5 * (rmax + rmin)
        out["eps"][i] = max(0.5 * (rmax - rmin) / out["R0_geom"][i], 1e-4) if lv > 0 else 1e-4

    out["R_ax"] = float(R_ax)

    # a level whose contour failed to close leaves NaN behind; fill it from its
    # neighbours by linear interpolation, so a Picard loop never sees a poisoned
    # point (the axis and the two extreme levels keep their analytic values).
    for k in names:
        v = out[k]
        good = np.isfinite(v)
        if good.sum() >= 2 and not good.all():
            out[k] = np.interp(out["psi_n"], out["psi_n"][good], v[good])

    # ``q`` is the key the two consumers read: alias it AFTER the fill, otherwise
    # the axis level (which never gets a contour) would keep a NaN there.
    out["q"] = out["q_calc"].copy()
    return out


