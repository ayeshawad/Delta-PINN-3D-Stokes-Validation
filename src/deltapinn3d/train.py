"""
Training loop for the 3D Stokes Δ-PINN (PyTorch).

Adam for the bulk, optional L-BFGS fine-tuning (standard PINN recipe). Handles the
forward problem (physics + BC + body force) and the inverse problem (add sparse
velocity data). Returns the trained model and a loss history for plotting.

Requires torch — import this module only when actually training (kept out of the
package __init__ so the numpy-only core stays importable without torch).
"""
from __future__ import annotations
import numpy as np
import torch

from .stokes import stokes_loss


def _to_tensor(x, device):
    return torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)


def train_stokes(model, phi_nodes, ops, mu, wall_nodes, *,
                 body_force=None, data_idx=None, data_vals=None,
                 epochs=20000, lr=1e-3, lbfgs_finetune=True, lbfgs_steps=500,
                 weights=None, log_every=1000, seed=0, device="cpu",
                 input_is_coords=False):
    """Train and return (model, history dict of loss components per log step)."""
    torch.manual_seed(seed); np.random.seed(seed)
    model = model.to(device)
    phi = _to_tensor(phi_nodes, device)
    wall = torch.as_tensor(np.asarray(wall_nodes), dtype=torch.long, device=device)
    bf = None
    if body_force is not None:
        bf = _to_tensor(body_force, device)
    didx = dvals = None
    if data_idx is not None:
        didx = torch.as_tensor(np.asarray(data_idx), dtype=torch.long, device=device)
        dvals = _to_tensor(data_vals, device)
    w = {"w_pde": 1.0, "w_bc": 10.0, "w_data": 1.0, "w_div": 1.0, "w_gauge": 1.0}
    if weights:
        w.update(weights)

    def closure_loss():
        return stokes_loss(model, phi, ops, mu, wall, body_force=bf,
                           data_idx=didx, data_vals=dvals, **w)

    hist = {"step": [], "total": [], "pde": [], "bc": [], "data": [], "gauge": []}
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for it in range(epochs):
        opt.zero_grad()
        loss, parts = closure_loss()
        loss.backward()
        opt.step()
        if it % log_every == 0 or it == epochs - 1:
            hist["step"].append(it); hist["total"].append(float(loss))
            for k in ("pde", "bc", "data", "gauge"):
                hist[k].append(parts[k])

    if lbfgs_finetune:
        lbfgs = torch.optim.LBFGS(model.parameters(), max_iter=lbfgs_steps,
                                  line_search_fn="strong_wolfe")

        def closure():
            lbfgs.zero_grad()
            loss, _ = closure_loss()
            loss.backward()
            return loss
        lbfgs.step(closure)
        loss, parts = closure_loss()
        hist["step"].append(epochs); hist["total"].append(float(loss))
        for k in ("pde", "bc", "data", "gauge"):
            hist[k].append(parts[k])

    return model, hist


@torch.no_grad()
def predict(model, phi_nodes, device="cpu"):
    """Return (velocity (n,3), pressure (n,)) numpy arrays from the trained model."""
    phi = _to_tensor(phi_nodes, device)
    out = model.to(device)(phi).cpu().numpy()
    return out[:, :3], out[:, 3]
