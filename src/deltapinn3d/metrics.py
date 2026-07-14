"""
Error metrics for the validation study (numpy only).

Headline metrics (see docs plan, Step 3):
  E_u    relative L2 error of the velocity field
  E_p    relative L2 error of pressure (gauge-fixed: constant removed)
  E_tau  relative L2 error of wall shear stress on wall faces
  div    incompressibility residual ||div u|| (internal consistency check)
"""
from __future__ import annotations
import numpy as np


def rel_l2(pred: np.ndarray, ref: np.ndarray, mask=None) -> float:
    """Relative L2 error ||pred - ref|| / ||ref|| over optional node mask."""
    pred, ref = np.asarray(pred), np.asarray(ref)
    if mask is not None:
        pred, ref = pred[mask], ref[mask]
    denom = np.linalg.norm(ref)
    return float(np.linalg.norm(pred - ref) / (denom + 1e-30))


def gauge_fix(p: np.ndarray) -> np.ndarray:
    """Remove the additive constant (Stokes pressure is defined up to a constant)."""
    p = np.asarray(p)
    return p - p.mean()


def velocity_error(u_pred: np.ndarray, u_ref: np.ndarray, mask=None) -> float:
    return rel_l2(u_pred, u_ref, mask)


def pressure_error(p_pred: np.ndarray, p_ref: np.ndarray, mask=None) -> float:
    return rel_l2(gauge_fix(p_pred), gauge_fix(p_ref), mask)


def wss_error(tau_pred: np.ndarray, tau_ref) -> float:
    """tau_ref may be a scalar (analytic constant, e.g. Poiseuille) or an array."""
    tau_pred = np.asarray(tau_pred)
    if np.isscalar(tau_ref) or np.ndim(tau_ref) == 0:
        tau_ref = np.full_like(tau_pred, float(tau_ref))
    return rel_l2(tau_pred, tau_ref)


def peak_wss_error(tau_pred: np.ndarray, tau_ref) -> float:
    """Relative error of the maximum WSS (the hotspot — matters at throats/bends)."""
    tp = float(np.max(tau_pred))
    tr = float(tau_ref) if (np.isscalar(tau_ref) or np.ndim(tau_ref) == 0) else float(np.max(tau_ref))
    return abs(tp - tr) / (abs(tr) + 1e-30)


def divergence_norm(u_nodal: np.ndarray, Gx, Gy, Gz) -> float:
    """RMS of the discrete divergence of the velocity field at nodes."""
    d = Gx @ u_nodal[:, 0] + Gy @ u_nodal[:, 1] + Gz @ u_nodal[:, 2]
    return float(np.sqrt(np.mean(d ** 2)))


def summarize(u_pred, u_ref, tau_pred=None, tau_ref=None,
              p_pred=None, p_ref=None, ops=None, interior_mask=None) -> dict:
    """Bundle the standard metrics into a dict for logging / gate checks."""
    out = {"E_u": velocity_error(u_pred, u_ref, interior_mask)}
    if tau_pred is not None and tau_ref is not None:
        out["E_tau"] = wss_error(tau_pred, tau_ref)
        out["peak_wss_err"] = peak_wss_error(tau_pred, tau_ref)
    if p_pred is not None and p_ref is not None:
        out["E_p"] = pressure_error(p_pred, p_ref, interior_mask)
    if ops is not None:
        out["div"] = divergence_norm(u_pred, ops["Gx_np"], ops["Gy_np"], ops["Gz_np"])
    return out
