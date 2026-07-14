"""
PyTorch Delta-PINN model for 3D Stokes flow.

The network input is the Laplace-Beltrami positional encoding Φ(x) = [φ_1..φ_K],
NOT raw (x,y,z). Output is (u, v, w, p). Spatial derivatives for the physics loss
are computed with FEM operators (see stokes.py), following the paper's hybrid
FEM-NN approach — autodiff is used only for d(loss)/d(weights).
"""
from __future__ import annotations
import torch
import torch.nn as nn


class DeltaPINN(nn.Module):
    def __init__(self, n_eigen: int, hidden: int = 64, depth: int = 4,
                 n_out: int = 4, activation=nn.Tanh):
        """n_eigen = K positional-encoding dimension; n_out = 4 for (u,v,w,p)."""
        super().__init__()
        layers = [nn.Linear(n_eigen, hidden), activation()]
        for _ in range(depth - 1):
            layers += [nn.Linear(hidden, hidden), activation()]
        layers += [nn.Linear(hidden, n_out)]
        self.net = nn.Sequential(*layers)

    def forward(self, phi: torch.Tensor) -> torch.Tensor:
        """phi: (n_points, K) eigenfunction features -> (n_points, 4)."""
        return self.net(phi)

    def velocity_pressure(self, phi):
        out = self.forward(phi)
        return out[:, :3], out[:, 3]


def standard_pinn(hidden: int = 64, depth: int = 4, n_out: int = 4,
                  activation=nn.Tanh) -> nn.Module:
    """Matched baseline: identical MLP but input is raw (x,y,z) (Experiment E)."""
    layers = [nn.Linear(3, hidden), activation()]
    for _ in range(depth - 1):
        layers += [nn.Linear(hidden, hidden), activation()]
    layers += [nn.Linear(hidden, n_out)]
    return nn.Sequential(*layers)
