"""
Validate the 3D Laplace-Beltrami eigen-machinery against the ANALYTIC Neumann
spectrum of the unit box: λ = π²(i²+j²+k²), i,j,k ≥ 0.

This is the key scientific check for Step-1/Week-2 of the plan: it proves the LB
positional-encoding generalizes from 2D surfaces to a 3D VOLUME correctly.
"""
import numpy as np
from deltapinn3d import fem, eigen, geometry


def test_first_nonzero_neumann_eigenvalue_of_box():
    nodes, tets = geometry.unit_box_mesh(10, L=1.0)
    A, M = fem.assemble(nodes, tets)
    vals, vecs = eigen.laplace_beltrami_eigenfunctions(A, M, K=6, drop_constant=True)
    # analytic first nonzero Neumann eigenvalue = π² ≈ 9.8696 (triple multiplicity)
    target = np.pi ** 2
    # P1 FEM overestimates; coarse mesh -> allow ~12% discretization error
    assert 0.90 * target < vals[0] < 1.15 * target
    # first three should be near-degenerate (the 3 axis modes)
    assert vals[2] < 1.25 * vals[0]


def test_eigenfunctions_are_M_orthonormal():
    nodes, tets = geometry.unit_box_mesh(8)
    A, M = fem.assemble(nodes, tets)
    vals, vecs = eigen.laplace_beltrami_eigenfunctions(A, M, K=5)
    G = vecs.T @ (M @ vecs)          # should be identity
    assert np.allclose(G, np.eye(vecs.shape[1]), atol=1e-6)


def test_eigenvalues_are_nonnegative_and_sorted():
    nodes, tets = geometry.unit_box_mesh(6)
    A, M = fem.assemble(nodes, tets)
    vals, _ = eigen.laplace_beltrami_eigenfunctions(A, M, K=8)
    assert (vals >= -1e-8).all()
    assert np.all(np.diff(vals) >= -1e-8)
