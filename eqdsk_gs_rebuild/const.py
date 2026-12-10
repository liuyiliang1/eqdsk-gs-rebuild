# -*- coding: utf-8 -*-
"""Physical constants and JOREK normalisation factors.

All factors are pinned against the in-house reference case described in
the README ("The reference case").  ``tests/probe_normalisation.py`` is
not shipped: it needed the production run directory.

JOREK normalisation (from ``particles/mod_project_particles.f90:1379-1380``
and ``communication/eqdsk2jorek.f90:430,441,447-463``):

    n_norm   = central_density * 1e20          [m^-3]
    rho      = n_e / n_norm                    (rho_axis = 1 by construction)
    T_total  = T_jorek / (e * MU0 * n_norm)    [eV]   <-- TOTAL temperature
    T_e      = T_jorek / (2 * e * MU0 * n_norm) [eV]  <-- the factor 2 in
                 ``mod_project_particles.f90:1380`` is the *electron* one;
                 the comment there reads "factor 2 for electron temperature".
    p_Pa     = rho * T_jorek / MU0             [Pa]
    p_axis   = 590472.21 Pa  <->  T_jorek = 0.74203  (matches ``0.7101``-class values)
"""
import numpy as np

MU0 = 4e-7 * np.pi          # 1.2566370614359172e-6  (JOREK: zmu0 = 4.d-7 * PI)
E_CHARGE = 1.602176634e-19  # [C]
K_BOLTZ = 1.380649e-23      # [J/K]
ATOMIC_MASS_UNIT = 1.660539040e-27  # [kg] (JOREK models/constants.f90:17)
GAMMA_JOREK = 5.0 / 3.0     # adiabatic index (JOREK preset_parameters.f90)


def n_norm(central_density):
    """JOREK density normalisation [m^-3]."""
    return central_density * 1e20


def t_norm_eV_per_unit(central_density):
    """eV per JOREK temperature unit, for the **total** temperature."""
    return 1.0 / (E_CHARGE * MU0 * n_norm(central_density))


def t_norm_eV_per_unit_electron(central_density):
    """eV per JOREK temperature unit, for a **single species** (electron) temperature."""
    return 1.0 / (2.0 * E_CHARGE * MU0 * n_norm(central_density))


def rho_jorek(ne_SI, central_density):
    """SI number density [m^-3] -> JOREK rho."""
    return ne_SI / n_norm(central_density)


def T_jorek_from_pressure(p_Pa, ne_SI, central_density):
    """Pa + m^-3 -> JOREK temperature (total), exactly as eqdsk2jorek does it.

    ``T_ext = p_ext * zmu0 / rho_ext``  (``eqdsk2jorek.f90:462``)
    """
    return p_Pa * MU0 / rho_jorek(ne_SI, central_density)


def p_from_rho_T(rho, T_jorek):
    """JOREK (rho, T) -> pressure [Pa]."""
    return rho * T_jorek / MU0


def psi_n(psi, psi_axis, psi_bnd):
    """Normalised flux; 0 at the axis, 1 on the separatrix."""
    return (psi - psi_axis) / (psi_bnd - psi_axis)
