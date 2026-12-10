# -*- coding: utf-8 -*-
"""Target-profile ingestion and the psi_ext grid.

Reproduces, *exactly*, the two grids JOREK uses:

    psi_n(i)  = (i-1)/(n_psi-1),                       i = 1..n_psi     [0 .. 1]
    psi_ext   = [psi_n(1..n_psi), 1 + 0.4*k/n_sol, k=1..n_sol]          [0 .. 1.4]
    n_sol     = (n_psi-1)/2                                            (= 64 for n_psi=129)

Source: ``communication/eqdsk2jorek.f90:85`` (psi grid) and ``:387-388,425-428``
(n_sol/n_ext and the SOL extension). Verified numerically: the file grid in
``the in-house reference case\\jorek_density`` matches this recipe to 0.000e+00.

Inputs accepted:
  * a target-profile ``.xlsx`` with the columns psi, R[cm], ne[1e19], ne[m^-3],
    Te[keV], Ti[keV], p[kPa]
  * the plain 5-column ``ntpj.txt`` (psi, ne[1e19], Te[keV], Ti[keV], p[kPa])

Everything downstream works in **physical** units: ne [m^-3], Te/Ti [keV], p [Pa].
"""
import os
import numpy as np

E_CHARGE = 1.602176634e-19


# --------------------------------------------------------------------------------------
# xlsx / txt reading
# --------------------------------------------------------------------------------------
def _read_xlsx(path):
    import openpyxl
    wb = openpyxl.load_workbook(path, data_only=True)
    ws = wb.worksheets[0]
    rows = list(ws.iter_rows(values_only=True))
    head = [str(c).strip().lower() if c is not None else "" for c in rows[0]]

    def col(*cands):
        for c in cands:
            for k, h in enumerate(head):
                if h.replace(" ", "") == c:
                    return k
        raise KeyError("找不到列 %s，表头是 %s" % (cands, head))

    i_psi = col("psi")
    i_ne3 = col("ne(m-3)", "ne(m^-3)")
    i_te = col("te(kev)")
    i_ti = col("ti(kev)")
    i_p = col("pressure(kpa)", "p(kpa)")

    data = []
    for r in rows[1:]:
        try:
            if r[i_psi] is None or r[i_te] is None:
                continue
            data.append((float(r[i_psi]), float(r[i_ne3]), float(r[i_te]),
                         float(r[i_ti]), float(r[i_p])))
        except (TypeError, ValueError):
            continue
    arr = np.asarray(data, dtype=float)
    arr = arr[np.argsort(arr[:, 0])]
    _, uniq = np.unique(arr[:, 0], return_index=True)
    return arr[np.sort(uniq)]


def _read_txt(path):
    arr = np.loadtxt(path)
    if arr.ndim != 2 or arr.shape[1] < 5:
        raise ValueError("ntpj 风格文件应有 5 列，实际 %s" % (arr.shape,))
    arr = arr[np.argsort(arr[:, 0])]
    _, uniq = np.unique(arr[:, 0], return_index=True)
    arr = arr[np.sort(uniq)]
    psi, ne19, te, ti, pk = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3], arr[:, 4]
    return np.column_stack([psi, ne19 * 1e19, te, ti, pk])


def load_target(path):
    """Return dict(xn, ne, Te_keV, Ti_keV, p_Pa, source)."""
    ext = os.path.splitext(path)[1].lower()
    if ext in (".xlsx", ".xlsm"):
        arr = _read_xlsx(path)
    elif ext in (".txt", ".dat", ".csv"):
        arr = _read_txt(path)
    else:
        raise ValueError("不支持的文件类型: %s" % ext)
    return dict(xn=arr[:, 0], ne=arr[:, 1], Te_keV=arr[:, 2],
                Ti_keV=arr[:, 3], p_Pa=arr[:, 4] * 1e3,
                source=os.path.basename(path))


def check_target(t, rtol=2e-3):
    """p == n_e*(Te+Ti) in Pa — the only cross-check that catches unit errors."""
    p_from_teTi = t["ne"] * (t["Te_keV"] + t["Ti_keV"]) * 1e3 * E_CHARGE
    rel = np.abs(t["p_Pa"] - p_from_teTi) / np.maximum(np.abs(t["p_Pa"]), 1e-30)
    worst = float(np.max(rel[1:]))
    if worst > rtol:
        raise ValueError(
            "压力列与 n*(Te+Ti) 不自洽：最大相对偏差 %.3e > %.3e。"
            "通常说明 Te/Ti 不是 keV 或 p 不是 kPa。" % (worst, rtol))
    return worst


# --------------------------------------------------------------------------------------
# JOREK grids
# --------------------------------------------------------------------------------------
def jorek_psi_grid(n_psi=129, psi_max_sol=0.4):
    """The exact ``psi_ext`` grid JOREK builds.  Returns (psi_ext, n_psi, n_sol)."""
    assert (n_psi - 1) % 2 == 0, "n_psi 必须是奇数（n_sol=(n_psi-1)/2 要整除）"
    n_sol = (n_psi - 1) // 2
    n_ext = n_psi + n_sol
    psi = np.empty(n_ext)
    psi[:n_psi] = np.linspace(0.0, 1.0, n_psi)
    psi[n_psi:] = 1.0 + psi_max_sol * np.arange(1, n_sol + 1) / float(n_sol)
    return psi, n_psi, n_sol


# --------------------------------------------------------------------------------------
# SOL extension
# --------------------------------------------------------------------------------------
def extend_to_sol(xn_ext, p_in, rho_in, T_in, n_psi, sig_p=0.35, sig_T=0.25):
    """Extend p / rho / T past psi_N=1 with exponential decay.

    The target table stops at psi_N=1. JOREK needs profiles out to 1.4. We
    decay p and T separately (each with its own scale length) and derive rho
    from the ideal relation rho = mu0 * p / T, which keeps the three files
    mutually consistent by construction.

    Returns dict(p, rho, T) of length len(xn_ext).
    """
    from .const import MU0
    n_ext = xn_ext.size
    p = np.empty(n_ext)
    rho = np.empty(n_ext)
    T = np.empty(n_ext)

    p[:n_psi] = p_in
    rho[:n_psi] = rho_in
    T[:n_psi] = T_in

    ds = xn_ext[n_psi:] - 1.0                       # 0 .. 0.4
    p[n_psi:] = p_in[-1] * np.exp(-ds / sig_p)
    T[n_psi:] = T_in[-1] * np.exp(-ds / sig_T)
    rho[n_psi:] = MU0 * p[n_psi:] / T[n_psi:]

    return dict(p=p, rho=rho, T=T)


def extend_p_only(xn_ext, p_in, n_psi, sig_p=0.35):
    """Only p, for the GS right-hand side (rho/T are not needed there)."""
    p = np.empty(xn_ext.size)
    p[:n_psi] = p_in
    p[n_psi:] = p_in[-1] * np.exp(-(xn_ext[n_psi:] - 1.0) / sig_p)
    return p
