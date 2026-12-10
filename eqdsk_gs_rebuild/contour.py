# -*- coding: utf-8 -*-
"""Extract a closed level contour from a (R, Z) grid with marching squares.

This is the ONLY contour extractor in the package.  It used to live in
``gs_solve.py`` -- the retired finite-difference solver -- where it was the one
piece still on the production path.  Splitting it out is deliberate: a solver
that no longer runs must not be the home of code that does.

WHY NOT MATPLOTLIB
    This routine is on the critical path (the solution domain boundary is the
    g-file's ``psi = ssibry`` contour), and a plotting library must not be a
    hard dependency of a solver that runs headless on a cluster.  matplotlib's
    ``contour`` also cannot be asked for a single level without allocating a
    Figure.

THE PART THAT IS EASY TO GET WRONG
    Chain crossings by NEAREST NEIGHBOUR and you get it wrong at a double-null
    X point, where two branches of the same level pass within a cell or two of
    each other: the walk jumps branches and returns a ring stitched from both.
    Measured on the EHL g-file, that produced a ring of area 1.83 m2 against the
    true 2.61 m2, and 37% of grid cells landed on the wrong side of the
    boundary.

    So crossings are linked by their EDGE IDENTITY instead.  Every crossing
    sits on exactly one grid edge (``("H", j, i)`` horizontal or ``("V", j, i)``
    vertical), and marching squares inside each cell pairs exactly those two
    edges.  The pairing is then exact by construction -- there is no distance
    test to get wrong.

    ``tests/test_contour_parity.py`` pins the result against matplotlib: same
    vertex count, area to 2.7e-15 relative, and 0/16641 cells on the wrong side.
"""
from __future__ import print_function

from collections import defaultdict

import numpy as np

# Corner order a=BL, b=BR, c=TR, d=TL -> bits 1, 2, 4, 8.
# Ambiguous saddles (masks 5 and 10) are resolved by the cell-centre value, the
# same rule matplotlib uses, and are handled separately below.
_PAIRS = {
    1: (("H", 0, 0), ("V", 0, 0)),
    2: (("H", 0, 0), ("V", 0, 1)),
    3: (("V", 0, 0), ("V", 0, 1)),
    4: (("V", 0, 1), ("H", 1, 0)),
    6: (("H", 0, 0), ("H", 1, 0)),
    7: (("V", 0, 0), ("H", 1, 0)),
    8: (("H", 1, 0), ("V", 0, 0)),
    9: (("H", 0, 0), ("H", 1, 0)),
    11: (("V", 0, 1), ("H", 1, 0)),
    12: (("V", 0, 0), ("V", 0, 1)),
    13: (("H", 0, 0), ("V", 0, 1)),
    14: (("H", 0, 0), ("V", 0, 0)),
}


def contour_path(R, Z, field, level):
    """Closed contour of ``field`` at ``level``: longest ring as an (n, 2) array.

    Rings that touch the grid boundary are DISCARDED: an open contour means the
    level leaves the box, and quietly accepting a truncated ring would hand the
    solver a domain that is not the plasma.

    Returns (n, 2) ``[R, Z]`` with the first vertex repeated at the end, or None.
    """
    R = np.asarray(R, dtype=float)
    Z = np.asarray(Z, dtype=float)
    F = np.asarray(field, dtype=float)
    if F.shape != (Z.size, R.size):
        raise ValueError("field must be [nZ, nR] = %r, got %r"
                         % ((Z.size, R.size), F.shape))
    lev = float(level)
    nz, nr = F.shape

    above = F >= lev                       # ties count as "above": consistent
    if above.all() or not above.any():
        return None

    # ---- crossing coordinate for every edge, computed on demand and cached ---
    cache = {}

    def h_point(j, i):
        """Crossing on the horizontal edge (j,i)-(j,i+1)."""
        key = ("H", j, i)
        if key not in cache:
            f0, f1 = F[j, i], F[j, i + 1]
            w = 0.0 if f1 == f0 else (lev - f0) / (f1 - f0)
            cache[key] = (R[i] + w * (R[i + 1] - R[i]), Z[j])
        return cache[key]

    def v_point(j, i):
        """Crossing on the vertical edge (j,i)-(j+1,i)."""
        key = ("V", j, i)
        if key not in cache:
            f0, f1 = F[j, i], F[j + 1, i]
            w = 0.0 if f1 == f0 else (lev - f0) / (f1 - f0)
            cache[key] = (R[i], Z[j] + w * (Z[j + 1] - Z[j]))
        return cache[key]

    def edge_key(kind, dj, di, j, i):
        return (kind, j + dj, i + di)

    def point_of(key):
        kind, j, i = key
        return h_point(j, i) if kind == "H" else v_point(j, i)

    # ---- marching squares: which two edges does each cell cut? --------------
    seg_a = []      # edge-key of the first end of each segment
    seg_b = []      # edge-key of the second end
    for j in range(nz - 1):
        for i in range(nr - 1):
            a = above[j, i]
            b = above[j, i + 1]
            c = above[j + 1, i + 1]
            d = above[j + 1, i]
            mask = (1 if a else 0) | (2 if b else 0) | (4 if c else 0) | (8 if d else 0)
            if mask == 0 or mask == 15:
                continue
            if mask in (5, 10):
                centre = 0.25 * (F[j, i] + F[j, i + 1] + F[j + 1, i + 1] + F[j + 1, i])
                ctr_above = centre >= lev
                if mask == 5:
                    # a,c above.
                    if ctr_above:
                        pairs = ((("V", 0, 0), ("V", 0, 1)), (("H", 0, 0), ("H", 1, 0)))
                    else:
                        pairs = ((("V", 0, 0), ("H", 0, 0)), (("V", 0, 1), ("H", 1, 0)))
                else:
                    # b,d above.
                    if ctr_above:
                        pairs = ((("V", 0, 0), ("H", 0, 0)), (("V", 0, 1), ("H", 1, 0)))
                    else:
                        pairs = ((("V", 0, 0), ("V", 0, 1)), (("H", 0, 0), ("H", 1, 0)))
            else:
                pairs = (_PAIRS[mask],)
            for k1, k2 in pairs:
                seg_a.append(edge_key(k1[0], k1[1], k1[2], j, i))
                seg_b.append(edge_key(k2[0], k2[1], k2[2], j, i))

    if not seg_a:
        return None

    # ---- link segments through edge identity -------------------------------
    # Each edge key appears in at most two segments (a ring passing through an
    # edge enters and leaves once).  Saddle centrings can make it appear once.
    adj = defaultdict(list)
    for s, (k1, k2) in enumerate(zip(seg_a, seg_b)):
        adj[k1].append((s, k2))
        adj[k2].append((s, k1))

    # Edge keys on the outer grid boundary: a ring using any of them is open.
    def on_grid_edge(key):
        kind, j, i = key
        if kind == "H":
            return j == 0 or j == nz - 1
        return i == 0 or i == nr - 1

    used = [False] * len(seg_a)
    best = None
    best_len = 0.0
    for s0 in range(len(seg_a)):
        if used[s0]:
            continue
        # Walk forward from s0 through alternating segments/edges.
        chain_edges = [seg_a[s0]]
        pts = [point_of(seg_a[s0]), point_of(seg_b[s0])]
        chain_edges.append(seg_b[s0])
        used[s0] = True
        closed = False
        open_ring = False
        cur_edge = seg_b[s0]
        cur_seg = s0
        while True:
            nxt = [t for t in adj[cur_edge] if t[0] != cur_seg]
            if not nxt:
                break
            # If two segments meet at this edge (non-manifold), stop: accepting
            # either one is a guess.
            if len(nxt) > 1:
                open_ring = True
                break
            s1, other = nxt[0]
            if s1 == s0:
                closed = True
                break
            if used[s1]:
                break
            used[s1] = True
            cur_seg = s1
            cur_edge = other
            chain_edges.append(other)
            pts.append(point_of(other))
        if any(on_grid_edge(k) for k in chain_edges):
            open_ring = True
        if not closed or open_ring or len(pts) < 9:
            continue
        p = np.asarray(pts, dtype=float)
        # matplotlib keeps the LONGEST contour; length by perimeter is the
        # stable analogue (vertex count depends on how the grid is cut).
        per = float(np.sum(np.hypot(np.diff(p[:, 0]), np.diff(p[:, 1]))))
        if per > best_len:
            best, best_len = p, per

    if best is None:
        return None
    if not np.allclose(best[0], best[-1]):
        best = np.vstack([best, best[0]])
    return best
