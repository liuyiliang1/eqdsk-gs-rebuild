# -*- coding: utf-8 -*-
"""Write the three JOREK profile files (density / temperature / ffprime).

Format pinned against ``communication/eqdsk2jorek.f90:479-501`` and the
production files in ``the in-house reference case``:

    jorek_density       psi_N  rho_jorek
    jorek_temperature   psi_N  T_jorek
    jorek_ffprime       psi_N  FF'        (= df2, the EQDSK df2 array)

Rows = ``n_ext = n_psi + (n_psi-1)/2`` (193 for n_psi=129).
Grid  = ``psi_n = linspace(0,1,n_psi)`` then ``1 + 0.4*k/n_sol``.

Relationship that ties the three files to the target table (all verified in
``tests/``):

    rho_jorek = ne / (central_density*1e20)
    T_jorek   = p_Pa * mu0 / rho_jorek        ( {@ eqdsk2jorek.f90:462} )
    p_J       = rho*T_jorek = mu0 * p_Pa      ( measured ratio 0.99966 )

The ffprime file carries ``df2 = F * dF/dpsi_phys`` — i.e. the EQDSK convention
(probe: median relative error 0.0000 for ``dpr = dp/dpsi`` and ``df2 = F dF/dpsi``).

Sign: ``eqdsk2jorek.f90:482-490`` writes ``df2`` as-is when ``xip > 0`` and
``-df2`` otherwise. We always write the raw ``df2`` (our Ip will be positive).
"""
import os
import numpy as np

from .const import MU0


def write_profile(path, xn, y, header=None):
    """One column pair per line, Fortran-list readable by ``readProf``."""
    with open(path, "w", encoding="ascii", newline="\n") as fh:
        if header:
            fh.write("# " + header + "\n")
        for a, b in zip(xn, y):
            fh.write("%.15e %.15e\n" % (a, b))
    return path


def write_all(outdir, xn_ext, rho_ext, T_ext, df2_ext, tag=None):
    """Write the three files plus a companion ``profiles_meta.txt``."""
    os.makedirs(outdir, exist_ok=True)
    suffix = "" if not tag else "_" + tag
    p1 = write_profile(os.path.join(outdir, "jorek_density" + suffix), xn_ext, rho_ext,
                       "rho_jorek(psi_N); JOREK units (rho_axis = 1)")
    p2 = write_profile(os.path.join(outdir, "jorek_temperature" + suffix), xn_ext, T_ext,
                       "T_jorek(psi_N); total temperature, JOREK units")
    p3 = write_profile(os.path.join(outdir, "jorek_ffprime" + suffix), xn_ext, df2_ext,
                       "FF' = F*dF/dpsi_phys (EQDSK df2 convention)")
    return dict(density=p1, temperature=p2, ffprime=p3)


def check_written(path, n_ext=None, monotonic=True):
    """Assert what JOREK's ``check_num_prof`` asserts."""
    a = np.loadtxt(path)
    assert a.ndim == 2 and a.shape[1] == 2, "%s 不是两列" % path
    x, y = a[:, 0], a[:, 1]
    msgs = []
    if abs(x[0]) > 1e-6:
        msgs.append("首点不是 psi_N=0")
    if x[-1] < 1.0:
        msgs.append("末点未覆盖 psi_N=1")
    if n_ext is not None and x.size != n_ext:
        msgs.append("行数 %d != n_ext %d" % (x.size, n_ext))
    if monotonic and np.any(np.diff(x) <= 0):
        bad = np.where(np.diff(x) <= 0)[0]
        msgs.append("psi_N 非严格单调（首个坏点 idx=%d）" % bad[0])
    if np.any(~np.isfinite(y)):
        msgs.append("含 NaN/Inf")
    return msgs
