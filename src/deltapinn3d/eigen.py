"""
Generalized eigenproblem for the Laplace-Beltrami positional encoding.

Solve  A v = λ M v  for the K smallest eigenvalues, where A, M come from fem.assemble.
The eigenvectors v_k (nodal values of φ_k) become the Delta-PINN network inputs.

Uses scipy ARPACK in shift-invert mode (sigma≈0) because A is only positive
*semi*-definite (the constant mode has λ=0). For >100k-DOF production meshes,
swap in SLEPc (via FEniCSx/PETSc) or lobpcg + AMG; the returned arrays are the same.
"""
from __future__ import annotations
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh


def laplace_beltrami_eigenfunctions(A: sp.spmatrix, M: sp.spmatrix, K: int,
                                    drop_constant: bool = True):
    """Return (eigvals, eigvecs) for the K smallest eigenpairs of A v = λ M v.

    eigvecs are M-orthonormal (v_j^T M v_k = δ_jk), columns = eigenfunctions.
    If drop_constant, the trivial λ≈0 constant mode is removed (K useful modes returned).
    """
    k_solve = K + 1 if drop_constant else K
    # shift-invert around ~0 pulls out the smallest eigenvalues efficiently
    vals, vecs = eigsh(A.tocsc(), k=k_solve, M=M.tocsc(),
                       sigma=1e-10, which="LM")
    order = np.argsort(vals)
    vals, vecs = vals[order], vecs[:, order]
    if drop_constant:
        vals, vecs = vals[1:], vecs[:, 1:]
    return vals, vecs


def interpolate_to_points(eigvecs: np.ndarray, nodes: np.ndarray, tets: np.ndarray,
                          query: np.ndarray):
    """Barycentric interpolation of nodal eigenfunctions to arbitrary query points.

    Gives Φ(x) = [φ_1(x)..φ_K(x)] for collocation/data points that are not mesh nodes.
    Naive O(n_query * n_elem) search — fine for tests; use a cKDTree / scipy Delaunay
    locator for production. Points outside the mesh fall back to nearest node.
    """
    from scipy.spatial import cKDTree
    q = np.atleast_2d(query)
    out = np.zeros((len(q), eigvecs.shape[1]))
    tet_centroids = nodes[tets].mean(axis=1)
    tree = cKDTree(tet_centroids)
    for i, x in enumerate(q):
        # check a handful of nearest tets for containment
        _, cand = tree.query(x, k=min(8, len(tets)))
        placed = False
        for e in np.atleast_1d(cand):
            c = nodes[tets[e]]
            bary = _barycentric(c, x)
            if np.all(bary >= -1e-8):
                out[i] = bary @ eigvecs[tets[e]]
                placed = True
                break
        if not placed:                       # outside mesh -> nearest node
            nn = np.argmin(np.linalg.norm(nodes - x, axis=1))
            out[i] = eigvecs[nn]
    return out


def _barycentric(coords: np.ndarray, x: np.ndarray) -> np.ndarray:
    p0, p1, p2, p3 = coords
    T = np.stack([p1 - p0, p2 - p0, p3 - p0], axis=1)  # (3,3)
    lam123 = np.linalg.solve(T, x - p0)
    return np.array([1.0 - lam123.sum(), *lam123])
