"""
Shared orchestration for all experiments (A–F).

Pipeline: config -> mesh -> FEM operators + LB encoding -> train Δ-PINN ->
evaluate metrics vs reference -> check go/no-go gates -> save outputs.

Torch is imported lazily inside run_training so mesh/encoding steps work without it.
Run experiment scripts from the repo root with  PYTHONPATH=src.
"""
from __future__ import annotations
import os
import json
import time
import numpy as np
import yaml

from deltapinn3d import geometry, encoding, surface, wss, metrics, reference


# ---------------------------------------------------------------- config / mesh
def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def make_mesh(cfg):
    """Dispatch on geometry.type -> (nodes, tets, wall_mask)."""
    g = cfg["geometry"]
    t = g["type"]
    if t == "cylinder":
        return geometry.cylinder_mesh(g["radius"], g["length"],
                                      g.get("n_r", 6), g.get("n_theta", 16), g.get("n_z", 20))
    if t == "bent":
        return geometry.bent_pipe_mesh(g["radius"], g["bend_Rc"], g.get("bend_deg", 90.0),
                                       g.get("n_r", 6), g.get("n_theta", 16), g.get("n_s", 24))
    if t == "stenosis":
        return geometry.stenosis_mesh(g["radius"], g["length"], g.get("throat_frac", 0.5),
                                      g.get("throat_width", 2.0), g.get("n_r", 6),
                                      g.get("n_theta", 16), g.get("n_z", 40))
    if t == "box":
        nodes, tets = geometry.unit_box_mesh(g.get("n", 8), g.get("length", 1.0))
        _, bmask = surface.node_normals(nodes, tets)
        return nodes, tets, bmask
    if t == "mesh_file":
        import meshio
        m = meshio.read(g["path"])
        nodes = m.points.astype(float)
        tets = None
        for cell in m.cells:
            if cell.type in ("tetra", "tetra10"):
                tets = cell.data[:, :4].astype(int); break
        if tets is None:
            raise ValueError("No tetrahedral cells found in " + g["path"])
        _, bmask = surface.node_normals(nodes, tets)
        return nodes, tets, bmask
    raise ValueError(f"unknown geometry type {t}")


# ---------------------------------------------------------------- case assembly
def build_case(cfg, cache_dir="outputs/cache"):
    nodes, tets, wall = make_mesh(cfg)
    K = cfg["eigen"]["K"]
    feats, evals, meta = encoding.build_encoding(
        nodes, tets, K, standardize=cfg["eigen"].get("standardize", True),
        cache_dir=cache_dir)
    bundle = encoding.build_operator_bundle(nodes, tets)
    normals, _ = surface.node_normals(nodes, tets)
    return {"nodes": nodes, "tets": tets, "wall": wall, "features": feats,
            "evals": evals, "bundle": bundle, "normals": normals, "cfg": cfg}


def body_force(cfg, n_nodes):
    """Constant axial body force = pressure gradient G (drives Poiseuille cleanly)."""
    G = cfg["physics"].get("pressure_gradient_G", 0.0)
    axis = cfg["physics"].get("flow_axis", 2)
    b = np.zeros(3); b[axis] = G
    return b


# ---------------------------------------------------------------- reference
def reference_field(case):
    """Return (u_ref (n,3) or None, tau_ref scalar/array or None)."""
    cfg = case["cfg"]; g = cfg["geometry"]; phys = cfg["physics"]
    if g["type"] == "cylinder":
        u_ref, tau_ref = reference.poiseuille_reference(
            case["nodes"], g["radius"], phys["mu"],
            phys["pressure_gradient_G"], axis=phys.get("flow_axis", 2))
        return u_ref, tau_ref
    # bent / stenosis / mesh_file: needs a FEniCSx reference (see reference.py) or a
    # precomputed npz path in cfg['reference']['npz']; otherwise metrics are skipped.
    ref = cfg.get("reference", {})
    if ref.get("npz") and os.path.exists(ref["npz"]):
        d = np.load(ref["npz"])
        return d["u_ref"], (d["tau_ref"] if "tau_ref" in d else None)
    return None, None


# ---------------------------------------------------------------- train / eval
def run_training(case, *, inverse=False, data_idx=None, data_vals=None,
                 input_coords=False, seed=0):
    """Train a Δ-PINN (or standard PINN if input_coords) and return (predict_fn, hist)."""
    import torch  # lazy
    from deltapinn3d import train as trainmod
    from deltapinn3d.model import DeltaPINN, standard_pinn
    from deltapinn3d.stokes import make_torch_ops

    cfg = case["cfg"]
    ops = make_torch_ops(case["bundle"])
    K = cfg["eigen"]["K"]
    mcfg = cfg["model"]

    if input_coords:                      # baseline: raw (x,y,z), operators via FEM still
        net = standard_pinn(mcfg["hidden"], mcfg["depth"])
        feats = case["nodes"].astype(np.float32)
        # normalize coords to ~unit box for conditioning
        feats = (feats - feats.mean(0)) / (feats.std(0) + 1e-9)
    else:
        net = DeltaPINN(K, mcfg["hidden"], mcfg["depth"])
        feats = case["features"]

    bf = body_force(cfg, len(case["nodes"]))
    tr = cfg["train"]
    model, hist = trainmod.train_stokes(
        net, feats, ops, cfg["physics"]["mu"], np.where(case["wall"])[0],
        body_force=bf, data_idx=data_idx, data_vals=data_vals,
        epochs=tr["epochs"], lr=tr["lr"], lbfgs_finetune=tr.get("lbfgs_finetune", True),
        weights={f"w_{k}": v for k, v in cfg["loss_weights"].items()},
        seed=seed, log_every=max(1, tr["epochs"] // 20))

    def predict():
        return trainmod.predict(model, feats)
    return predict, hist


def evaluate(case, u_pred, p_pred):
    """Compute standard metrics vs reference (if available)."""
    cfg = case["cfg"]; phys = cfg["physics"]
    wall_idx = np.where(case["wall"])[0]
    tau_pred, _ = wss.extract_wss_elementwise(case["nodes"], case["tets"],
                                              u_pred, phys["mu"], case["wall"])
    u_ref, tau_ref = reference_field(case)
    out = {"div": metrics.divergence_norm(u_pred, case["bundle"]["Gx"],
                                          case["bundle"]["Gy"], case["bundle"]["Gz"]),
           "wss_pred_median": float(np.median(tau_pred)),
           "wss_pred_peak": float(np.max(tau_pred))}
    if u_ref is not None:
        out["E_u"] = metrics.velocity_error(u_pred, u_ref)
    if tau_ref is not None:
        out["E_tau"] = metrics.wss_error(tau_pred, tau_ref)
        out["peak_wss_err"] = metrics.peak_wss_error(tau_pred, tau_ref)
        out["wss_ref"] = float(tau_ref) if np.ndim(tau_ref) == 0 else float(np.median(tau_ref))
    return out, tau_pred


def check_gates(metrics_dict, cfg):
    gates = cfg.get("gates", {})
    result = {}
    if "E_u_max" in gates and "E_u" in metrics_dict:
        result["E_u"] = metrics_dict["E_u"] <= gates["E_u_max"]
    if "E_tau_max" in gates and "E_tau" in metrics_dict:
        result["E_tau"] = metrics_dict["E_tau"] <= gates["E_tau_max"]
    result["PASS"] = all(result.values()) if result else None
    return result


def save_outputs(name, payload, out_dir="outputs"):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{name}.json")
    with open(path, "w") as f:
        json.dump(payload, f, indent=2, default=float)
    return path


def banner(msg):
    print("\n" + "=" * 70 + f"\n{msg}\n" + "=" * 70)
