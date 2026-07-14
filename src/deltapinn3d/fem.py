"""
Finite-element assembly on linear (P1) tetrahedral meshes.

This is the 3D-volumetric core that the Delta-PINN method needs:
  - stiffness matrix   A_ij = ∫ ∇N_i · ∇N_j dΩ   (weak Laplacian / Laplace-Beltrami)
  - mass matrix        M_ij = ∫ N_i N_j dΩ
  - nodal gradient operators Gx, Gy, Gz

The original Delta-PINN repo (fsahli/Delta-PINNs, Mesh.py) does exactly this for
*triangular surface* meshes. Here we swap triangle shape functions for tetrahedral
ones so the same generalized eigenproblem  A v = λ M v  runs on a 3D volume.

Pure numpy/scipy — no PyTorch/FEniCSx needed, so it is unit-testable anywhere.
For >100k-element production meshes you can replace this with a FEniCSx assembly
(see environment.yml); the API (A, M, gradients) is intentionally the same.
"""
from __future__ import annotations
import numpy as np
import scipy.sparse as sp


def _element_gradients(coords: np.ndarray):
    """P1 shape-function gradients (constant per element) and signed volume.

    coords: (4, 3) node coordinates of one tetrahedron.
    returns: grads (4, 3) rows = ∇N_a,  vol (positive volume).
    """
    p0, p1, p2, p3 = coords
    T = np.stack([p1 - p0, p2 - p0, p3 - p0], axis=0)  # (3,3)
    detT = np.linalg.det(T)
    vol = abs(detT) / 6.0
    # gradients of N1,N2,N3 are rows of inv(T)^T; N0 gradient closes the sum to zero
    Tinv = np.linalg.inv(T)
    g123 = Tinv.T                     # (3,3): rows are ∇N1, ∇N2, ∇N3
    g0 = -g123.sum(axis=0, keepdims=True)
    grads = np.vstack([g0, g123])     # (4,3)
    return grads, vol


def assemble(nodes: np.ndarray, tets: np.ndarray, lumped_mass: bool = False):
    """Assemble global stiffness A and mass M for a P1 tetrahedral mesh.

    nodes: (n_nodes, 3) float array.
    tets:  (n_elem, 4) int array of node indices.
    returns: A (csr), M (csr), each (n_nodes, n_nodes), symmetric.
    """
    n = len(nodes)
    rows, cols, kdat, mdat = [], [], [], []
    # consistent mass template for a linear tet: (V/20) * (2 on diag, 1 off-diag)
    mass_tpl = (np.ones((4, 4)) + np.eye(4)) / 20.0
    for elem in tets:
        c = nodes[elem]                      # (4,3)
        grads, vol = _element_gradients(c)
        Ke = vol * (grads @ grads.T)         # (4,4) element stiffness
        if lumped_mass:
            Me = np.diag(np.full(4, vol / 4.0))
        else:
            Me = vol * mass_tpl              # (4,4) element mass
        for a in range(4):
            for b in range(4):
                rows.append(elem[a]); cols.append(elem[b])
                kdat.append(Ke[a, b]); mdat.append(Me[a, b])
    A = sp.coo_matrix((kdat, (rows, cols)), shape=(n, n)).tocsr()
    M = sp.coo_matrix((mdat, (rows, cols)), shape=(n, n)).tocsr()
    return A, M


def gradient_operators(nodes: np.ndarray, tets: np.ndarray):
    """Nodal gradient operators Gx, Gy, Gz (csr, n_nodes x n_nodes).

    For a nodal field f, (Gx @ f) approximates ∂f/∂x at nodes via volume-weighted
    averaging of the (constant) per-element gradients. Used to build the Stokes
    momentum/continuity residual and to extract the wall velocity gradient for WSS.
    """
    n = len(nodes)
    rows, cx, cy, cz = [], [], [], []
    node_vol = np.zeros(n)
    for elem in tets:
        c = nodes[elem]
        grads, vol = _element_gradients(c)   # grads[a] = ∇N_a
        for a in range(4):          # node receiving the contribution
            node_vol[elem[a]] += vol / 4.0
            for b in range(4):      # field node b
                rows.append(elem[a])
                # contribution of f_b to ∂f/∂x at node a, volume weighted
                w = vol / 4.0
                cx.append((elem[b], w * grads[b, 0]))
                cy.append((elem[b], w * grads[b, 1]))
                cz.append((elem[b], w * grads[b, 2]))

    def _build(col_data):
        cols = [cd[0] for cd in col_data]
        vals = [cd[1] for cd in col_data]
        G = sp.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()
        # normalize each row by the node's accumulated volume -> averaged gradient
        inv = sp.diags(1.0 / np.maximum(node_vol, 1e-30))
        return (inv @ G).tocsr()

    return _build(cx), _build(cy), _build(cz)
