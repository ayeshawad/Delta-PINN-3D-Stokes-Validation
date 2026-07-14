"""
Steady incompressible Stokes residual via FEM operators (hybrid FEM-NN).

Governing equations (body force b optional):
    momentum:    mu * ∇²u - ∇p + b = 0     (3 components)
    continuity:  ∇·u = 0

We evaluate the network at all mesh nodes to get nodal (u,v,w,p), then apply the
precomputed sparse FEM operators to form the residual — reusing the SAME A, M and
gradient operators assembled for the eigenproblem (the paper's hybrid FEM-NN idea).

Driving Poiseuille flow: use a constant body force b=(0,0,G). Then the pressure is
uniform and WSS = G*R/2 analytically, so no pressure BC is needed — cleanest PoC.

Operators are torch sparse tensors (convert scipy csr with sparse_from_scipy).
"""
from __future__ import annotations
import numpy as np
import torch


def sparse_from_scipy(mat) -> torch.Tensor:
    coo = mat.tocoo()
    idx = torch.tensor(np.vstack([coo.row, coo.col]), dtype=torch.long)
    val = torch.tensor(coo.data, dtype=torch.float32)
    return torch.sparse_coo_tensor(idx, val, coo.shape).coalesce()


def make_torch_ops(bundle) -> dict:
    """scipy operator bundle (encoding.build_operator_bundle) -> torch sparse dict.

    Keeps numpy copies (…_np) so metrics.divergence_norm can reuse them.
    """
    ops = {k: sparse_from_scipy(bundle[k]) for k in ("Gx", "Gy", "Gz", "L")}
    ops.update({"Gx_np": bundle["Gx"], "Gy_np": bundle["Gy"], "Gz_np": bundle["Gz"]})
    return ops


def _spmv(mat, vec):
    return torch.sparse.mm(mat, vec.unsqueeze(1)).squeeze(1)


def stokes_residual(u_nodal, p_nodal, ops, mu, body_force=None):
    """Momentum (n,3) and continuity (n,) residuals at nodes.

    body_force: None, a (3,) tensor, or an (n_nodes,3) tensor.
    """
    Gx, Gy, Gz, L = ops["Gx"], ops["Gy"], ops["Gz"], ops["L"]
    lap_u = torch.stack([-_spmv(L, u_nodal[:, i]) for i in range(3)], dim=1)  # ∇²u
    grad_p = torch.stack([_spmv(Gx, p_nodal), _spmv(Gy, p_nodal), _spmv(Gz, p_nodal)], dim=1)
    div_u = _spmv(Gx, u_nodal[:, 0]) + _spmv(Gy, u_nodal[:, 1]) + _spmv(Gz, u_nodal[:, 2])
    r_mom = mu * lap_u - grad_p
    if body_force is not None:
        r_mom = r_mom + body_force
    return r_mom, div_u


def stokes_loss(model, phi_nodes, ops, mu, wall_nodes,
                body_force=None, data_idx=None, data_vals=None,
                w_pde=1.0, w_bc=1.0, w_data=1.0, w_div=1.0, w_gauge=1.0,
                input_is_coords=False):
    """Total Δ-PINN Stokes loss.

    phi_nodes: (n_nodes, K) eigen-features (Δ-PINN) OR (n_nodes,3) coords (baseline).
    Pressure gauge: soft-anchored by penalizing the mean pressure (removes the null
    space); for exact gauge, additionally pin one node downstream of the network.
    """
    out = model(phi_nodes)
    u_nodal, p_nodal = out[:, :3], out[:, 3]
    r_mom, r_con = stokes_residual(u_nodal, p_nodal, ops, mu, body_force)

    L_pde = (r_mom ** 2).mean() + w_div * (r_con ** 2).mean()
    L_bc = (u_nodal[wall_nodes] ** 2).mean()                        # no-slip (soft)
    L_gauge = (p_nodal.mean()) ** 2                                 # pressure anchor
    L_data = torch.zeros((), dtype=u_nodal.dtype)
    if data_idx is not None:
        L_data = ((u_nodal[data_idx] - data_vals) ** 2).mean()      # sparse RBC data

    total = w_pde * L_pde + w_bc * L_bc + w_data * L_data + w_gauge * L_gauge
    return total, {"pde": float(L_pde), "bc": float(L_bc),
                   "data": float(L_data), "gauge": float(L_gauge)}
