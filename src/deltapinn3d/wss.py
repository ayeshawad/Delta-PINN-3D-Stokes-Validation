"""
Analytical references and wall-shear-stress (WSS) extraction.

Poiseuille (straight tube, radius R, viscosity mu, pressure gradient dP/dz=G):
  u_z(r)   = (G / (4 mu)) (R^2 - r^2)
  U_max    = G R^2 / (4 mu)
  tau_wall = mu |du_z/dr|_{r=R} = G R / 2        (this is the number to hit)

WSS from a trained volumetric network: apply the FEM gradient operators to nodal
velocity -> velocity-gradient tensor at wall nodes -> tangential viscous traction.
"""
from __future__ import annotations
import numpy as np


def poiseuille_velocity(r, R, mu, G):
    """Axial velocity profile u_z(r) for pressure gradient G = -dP/dz > 0."""
    return (G / (4.0 * mu)) * (R**2 - np.asarray(r) ** 2)


def poiseuille_wss(R, G):
    """Analytical wall shear stress magnitude = G R / 2 (independent of mu form)."""
    return G * R / 2.0


def extract_wss(velocity_nodal, Gx, Gy, Gz, wall_nodes, wall_normals, mu):
    """Tangential viscous WSS at wall nodes.

    velocity_nodal: (n_nodes, 3)  network velocity at mesh nodes.
    Gx,Gy,Gz:       nodal gradient operators (from fem.gradient_operators).
    wall_nodes:     indices of wall nodes.
    wall_normals:   (len(wall_nodes), 3) outward unit normals.
    returns: (len(wall_nodes),) WSS magnitude.
    """
    u, v, w = velocity_nodal[:, 0], velocity_nodal[:, 1], velocity_nodal[:, 2]
    # velocity gradient tensor grad(u)_{ij} = d u_i / d x_j  at every node
    gu = np.stack([Gx @ u, Gy @ u, Gz @ u], axis=1)   # rows -> d u/dx,dy,dz
    gv = np.stack([Gx @ v, Gy @ v, Gz @ v], axis=1)
    gw = np.stack([Gx @ w, Gy @ w, Gz @ w], axis=1)
    grad_u = np.stack([gu, gv, gw], axis=1)           # (n_nodes,3,3)

    out = np.zeros(len(wall_nodes))
    for i, (nd, n) in enumerate(zip(wall_nodes, wall_normals)):
        n = n / (np.linalg.norm(n) + 1e-30)
        S = mu * (grad_u[nd] + grad_u[nd].T)          # viscous stress (strain-rate) tensor
        t = S @ n                                     # traction vector
        t_tan = t - (t @ n) * n                       # remove wall-normal part
        out[i] = np.linalg.norm(t_tan)
    return out
