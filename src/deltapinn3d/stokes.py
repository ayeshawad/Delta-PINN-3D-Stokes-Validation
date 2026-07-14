"""
Steady incompressible Stokes residual via FEM operators (hybrid FEM-NN).

Governing equations:
    momentum:    mu * ∇²u - ∇p = 0     (3 components)
    continuity:  ∇·u = 0

We evaluate the network at all mesh nodes to get nodal (u,v,w,p), then apply the
precomputed sparse FEM operators to form the residual. This reuses the SAME A, M
and gradient operators assembled for the eigenproblem.

Operators expected as torch sparse tensors (convert scipy csr with sparse_from_scipy).
"""
from __future__ import annotations
import numpy as np
import torch


def sparse_from_scipy(mat) -> torch.Tensor:
    """scipy csr/coo -> torch sparse_coo float tensor."""
    coo = mat.tocoo()
    idx = torch.tensor(np.vstack([coo.row, coo.col]), dtype=torch.long)
    val = torch.tensor(coo.data, dtype=torch.float32)
    return torch.sparse_coo_tensor(idx, val, coo.shape).coalesce()


def stokes_residual(u_nodal, p_nodal, ops, mu: float):
    """Momentum + continuity residuals at nodes.

    u_nodal: (n_nodes, 3) torch;  p_nodal: (n_nodes,) torch.
    ops: dict with 'Gx','Gy','Gz' (nodal gradient) and 'L' (weak Laplacian = M^{-1}A),
         all torch sparse. Returns (r_mom (n,3), r_con (n,)).
    """
    Gx, Gy, Gz, L = ops["Gx"], ops["Gy"], ops["Gz"], ops["L"]

    def sp(mat, vec):
        return torch.sparse.mm(mat, vec.unsqueeze(1)).squeeze(1)

    lap_u = torch.stack([-sp(L, u_nodal[:, i]) for i in range(3)], dim=1)  # ∇²u
    grad_p = torch.stack([sp(Gx, p_nodal), sp(Gy, p_nodal), sp(Gz, p_nodal)], dim=1)
    div_u = sp(Gx, u_nodal[:, 0]) + sp(Gy, u_nodal[:, 1]) + sp(Gz, u_nodal[:, 2])

    r_mom = mu * lap_u - grad_p
    r_con = div_u
    return r_mom, r_con


def stokes_loss(model, phi_nodes, ops, mu, wall_nodes,
                data_idx=None, data_vals=None,
                w_pde=1.0, w_bc=1.0, w_data=1.0, w_div=1.0):
    """Total Delta-PINN Stokes loss. phi_nodes: (n_nodes, K) torch features.

    NOTE: pressure is defined up to a constant — pin one node or subtract the mean
    before comparing to a reference. See notebooks for the gauge handling.
    """
    out = model(phi_nodes)
    u_nodal, p_nodal = out[:, :3], out[:, 3]
    r_mom, r_con = stokes_residual(u_nodal, p_nodal, ops, mu)

    L_pde = (r_mom ** 2).mean() + w_div * (r_con ** 2).mean()
    L_bc = (u_nodal[wall_nodes] ** 2).mean()                    # no-slip u=0 (soft)
    L_data = torch.tensor(0.0)
    if data_idx is not None:
        L_data = ((u_nodal[data_idx] - data_vals) ** 2).mean()  # sparse RBC data
    return w_pde * L_pde + w_bc * L_bc + w_data * L_data, {
        "pde": float(L_pde), "bc": float(L_bc), "data": float(L_data)}
