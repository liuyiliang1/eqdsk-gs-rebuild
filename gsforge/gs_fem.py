# -*- coding: utf-8 -*-
"""gs_fem.py - Grad-Shafranov on the LCFS domain, built on gmsh + scikit-fem.

WEAK FORM (derived, and cross-checked against the MFEM Grad-Shafranov notes)

    Delta* psi  =  R d/dR( (1/R) dpsi/dR ) + d2psi/dZ2  =  R div( grad psi / R )
                =  -mu0 R^2 p'(psi) - F(psi) F'(psi)   ==  -R^2 J_phi / ... (signs
                   fixed by the p' convention below)

Multiply by a test function v that vanishes on the boundary and integrate:

    int v Delta* psi dA = - int (grad psi . grad v) / R dA

so the weak statement is

    int (grad psi . grad v) / R dA  =  int (mu0 R p' + FF'/R) v dA

NOTE the 1/R on BOTH sides (my first hand-rolled version dropped it on the left;
that is wrong and MFEM's a(psi,v) = int grad(psi).grad(v)/(mu_0 r) confirms it).

MESH: gmsh meshes the LCFS polygon directly (no staircase mask), so the X-point
corner is resolved by the mesher instead of by a finite-difference stencil.

CLOSURE: Delta_psi = psi_bnd - psi_axis is an INPUT, exactly as JOREK does it
(models/equilibrium.f90:215-221 takes delta_psi_GS from the fixed boundary
profile when the user does not supply one).  psi_axis is our single free
scalar, fixed by Dirichlet(psi_bnd) on the LCFS plus one Newton unknown; Ip and
q0 are then OUTPUTS and any mismatch with the reference is a physical signal,
not something to be forced away.  (An earlier plan -- root-find an amplitude
A = 1/Delta^2 so that Ip hits 3.0 MA -- is obsolete: it would fight the closure
JOREK itself uses.)
"""
import numpy as np
import gmsh
from skfem import (MeshTri, Basis, ElementTriP1, asm, BilinearForm,
                   LinearForm, condense)
from skfem.utils import solve
import scipy.sparse.linalg as spla

MU0 = 4e-7 * np.pi


# ---------------------------------------------------------------------------
# mesh
# ---------------------------------------------------------------------------
def mesh_polygon(poly, lc, refine=None, quiet=True):
    """Triangular mesh of the closed polygon ``poly`` (N x 2) via gmsh.

    Returns (mesh, boundary_facets).  ``boundary_facets`` are *facet* indices of
    the skfem mesh (NOT node indices) because ``basis.get_dofs(...)`` takes
    facets.  Feeding it node indices silently selects the wrong dofs and the
    Dirichlet condition then does nothing - that cost one debugging round.

    ``lc`` must be driven explicitly through the background mesh field and
    Mesh.CharacteristicLengthMin/Max: gmsh otherwise caps the spacing by the
    spacing of the 288 input vertices, so halving ``lc`` changes nothing.
    """
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0 if quiet else 1)
        gmsh.model.add("gs")
        pts = [gmsh.model.geo.addPoint(float(r), float(z), 0.0, lc)
               for r, z in poly]
        n = len(pts)
        lines = [gmsh.model.geo.addLine(pts[i], pts[(i + 1) % n]) for i in range(n)]
        cl = gmsh.model.geo.addCurveLoop(lines)
        surf = gmsh.model.geo.addPlaneSurface([cl])
        gmsh.model.geo.synchronize()

        gmsh.option.setNumber("Mesh.CharacteristicLengthMin", lc)
        gmsh.option.setNumber("Mesh.CharacteristicLengthMax", lc)
        gmsh.option.setNumber("Mesh.CharacteristicLengthFromCurvature", 0)
        gmsh.option.setNumber("Mesh.CharacteristicLengthExtendFromBoundary", 0)

        if refine:
            for (r0, z0, r1, z1, lc2) in refine:
                f = gmsh.model.mesh.field.add("Box")
                gmsh.model.mesh.field.setNumber(f, "VIn", lc2)
                gmsh.model.mesh.field.setNumber(f, "VOut", lc)
                gmsh.model.mesh.field.setNumber(f, "XMin", r0)
                gmsh.model.mesh.field.setNumber(f, "XMax", r1)
                gmsh.model.mesh.field.setNumber(f, "YMin", z0)
                gmsh.model.mesh.field.setNumber(f, "YMax", z1)
                gmsh.model.mesh.field.setNumber(f, "Thickness", 0.15)
                gmsh.model.mesh.field.setAsBackgroundMesh(f)
                gmsh.option.setNumber("Mesh.CharacteristicLengthMin", min(lc, lc2))

        gmsh.model.mesh.generate(2)
        gmsh.model.mesh.optimize("Laplace2D")

        ntags, ncoords, _ = gmsh.model.mesh.getNodes()
        coords = np.asarray(ncoords, dtype=float).reshape(-1, 3)
        typ, _, en = gmsh.model.mesh.getElements(dim=2)
        tris = None
        for t, e in zip(typ, en):
            if t == 2:
                tris = np.asarray(e, dtype=int).reshape(-1, 3)
    finally:
        gmsh.finalize()

    tag2idx = {int(t): i for i, t in enumerate(ntags)}
    tri0 = np.array([[tag2idx[int(x)] for x in row] for row in tris], dtype=int)

    p = np.ascontiguousarray(coords[:, :2].T)
    t = np.ascontiguousarray(tri0.T)
    m = MeshTri(p, t)
    return m, m.boundary_facets()


# ---------------------------------------------------------------------------
# operators
# ---------------------------------------------------------------------------
def assemble_gs(mesh, bnd_facets):
    """Assemble K (int grad psi . grad v / R) and the Dirichlet dofs.

    ``bnd_facets`` must be FACET indices (``mesh.boundary_facets()``).
    ``basis.get_dofs`` interprets its argument as facets; passing node indices
    there silently selects the wrong dofs and the Dirichlet condition does
    nothing at all.
    """
    basis = Basis(mesh, ElementTriP1())
    basis_dofs = basis.get_dofs(np.asarray(bnd_facets, dtype=int))

    @BilinearForm
    def kform(u, v, w):
        return (u.grad[0] * v.grad[0] + u.grad[1] * v.grad[1]) / w.x[0]

    K = asm(kform, basis)
    return basis, K, np.asarray(basis_dofs.all(), dtype=int)


def solve_dirichlet(K, f, dofs, vals):
    """Solve K u = f with u[dofs] = vals, by explicit elimination.

    ``skfem.utils.condense`` changed its return arity across versions, so the
    elimination is done by hand -- it is four lines and has no version risk.
    """
    dofs = np.asarray(dofs, dtype=int)
    vals = np.asarray(vals, dtype=float)
    free = np.setdiff1d(np.arange(K.shape[0]), dofs)
    u = np.zeros(K.shape[0])
    u[dofs] = vals

    rhs = f[free] - K[free][:, dofs] @ vals if dofs.size else f[free]
    if free.size:
        A_ff = K[free][:, free].tocsc()
        u[free] = spla.spsolve(A_ff, rhs)
    return u


def assemble_load(basis, nodal):
    """int coef(x) v dA, coef given as a NODAL vector.

    The integrand is interpolated inside the form from the nodal samples:
    a ``LinearForm`` cannot be handed a raw vector (``src * v`` broadcasts into
    ``(nqp, nelem, ndof)``).
    """
    u = basis.interpolate(np.asarray(nodal, dtype=float))

    @LinearForm
    def lform(v, w):
        return u * v

    return asm(lform, basis)


def assemble_l2_error(basis, num, exact):
    """Squared L2 norm of (num - exact) using the CONSISTENT mass matrix.

    Both arguments are NODAL vectors (length ``basis.N``).  The return value is
    the squared norm ``d^T M d``; the caller takes the square root.

    Lumping (``asm(v)``) drops the observed order to ~1 and degrades under
    refinement; only a consistent mass recovers second order.

    The first version of this function interpolated the difference and then
    multiplied the INTERPOLATED array by the mass matrix -- ``(nqp, nelem)``
    against ``(N, N)`` -- which raises a dimension mismatch.  Keep the vectors
    nodal: M is already the matrix that turns d into the integral.
    """
    d = np.asarray(num, dtype=float) - np.asarray(exact, dtype=float)
    if d.shape != (basis.N,):
        raise ValueError("assemble_l2_error expects nodal vectors of length %d, "
                         "got %r" % (basis.N, d.shape))

    @BilinearForm
    def mform(u, v, w):
        return u * v

    M = asm(mform, basis)
    return float(d @ M @ d)


def area(basis):
    """Total area of the meshed domain."""
    @LinearForm
    def one(v, w):
        return v

    return float(np.sum(asm(one, basis)))
