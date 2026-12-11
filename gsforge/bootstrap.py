# -*- coding: utf-8 -*-
"""Sauter bootstrap current, ported from JOREK's own implementation.

Source of truth
---------------
``models/mod_bootstrap_functions.f90``, subroutine ``bootstrap_current`` -- the
main formula from Sauter, PoP 9 (1999) 3085 with the errata.  The coefficient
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
Inputs are JOREK code units, exactly as the Fortran takes them: ``rho``
normalised by ``n_norm`` (axis = 1 by construction), ``T`` in code units (a
single-temperature model600 run passes ``T/2`` to each species), ``psi`` and
its ``(R, Z)`` gradients in code units, ``B`` normalised by the axis field.
The returned ``Jb`` is in code units of toroidal current density -- the same
units as the ``j`` the GS solver produces.
"""
from __future__ import annotations

import numpy as np

from .const import E_CHARGE, MU0

__all__ = [
    "L31", "L34", "L32", "alpha_bs", "ip_sign", "ft_from_eps",
    "bootstrap_current",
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


def ft_from_eps(eps):
    """Geometric trapped fraction ``1 - sqrt(1 - eps^2)``, floored at 0."""
    eps = np.asarray(eps, dtype=float)
    return 1.0 - np.sqrt(np.maximum(1.0 - eps ** 2, 0.0))


def ip_sign(psi_bnd, psi_axis):
    """``+1`` when ``psi`` increases outwards (the usual JOREK convention)."""
    return 1.0 if (psi_bnd - psi_axis) >= 0.0 else -1.0


def bootstrap_current(R, Z, psi_norm, ps0_x, ps0_y, rho0, rho_x, rho_y,
                      Ti0, Ti0_x, Ti0_y, Te0, Te0_x, Te0_y, q, ft, B_average,
                      F0, R_axis, minRad, psi_axis, psi_bnd, central_density,
                      *, F_local=None, eps_local=None, xpoint=False,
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
            dxa = np.hypot(R_xpoint[k] - R_axis, Z_xpoint[k])
            dist = np.hypot(np.asarray(R, float) - R_xpoint[k], np.asarray(Z, float) - Z_xpoint[k])
            Jb = Jb * (0.5 - 0.5 * np.tanh(-(dist - 0.05 * dxa) / 0.01))
    if variant == "jorek" and np.isfinite(bootstrap_psin_cutoff):
        Jb = np.where(psi_n > bootstrap_psin_cutoff, 0.0, Jb)

    return Jb
