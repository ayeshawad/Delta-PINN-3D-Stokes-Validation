"""
Experiment C — data sparsity & the cell-free (Fahraeus–Lindqvist) layer (Week 5).

RBC data is depleted near the wall. Provide dense interior data, then remove all
data within a wall-adjacent shell of thickness δ, and measure WSS accuracy vs δ.
This quantifies the biological feasibility of the eventual inverse problem.

Run:
    PYTHONPATH=src python experiments/exp_C_sparsity.py --config configs/experimentC_sparsity.yaml
Output: outputs/expC_sparsity.csv (E_tau vs δ/R).
"""
import argparse
import csv
import os
import numpy as np
import common as C
from deltapinn3d import surface


def wall_distance(nodes, tets, wall_mask):
    """Approximate distance of each node to the nearest wall node."""
    from scipy.spatial import cKDTree
    wall_pts = nodes[wall_mask]
    d, _ = cKDTree(wall_pts).query(nodes)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experimentC_sparsity.yaml")
    args = ap.parse_args()
    cfg = C.load_config(args.config)
    deltas = cfg["sweep"]["delta_over_R"]
    R = cfg["geometry"]["radius"]
    noise = cfg["sweep"].get("noise", 0.0)
    seeds = cfg["sweep"].get("seeds", [0])
    C.banner(f"Experiment C — cell-free-layer sweep δ/R = {deltas}")

    case0 = C.build_case(cfg)
    u_ref, _ = C.reference_field(case0)
    dwall = wall_distance(case0["nodes"], case0["tets"], case0["wall"])

    rows = []
    for delta in deltas:
        band = delta * R
        keep = np.where(dwall > band)[0]          # data only outside the cell-free shell
        for s in seeds:
            rng = np.random.default_rng(s)
            n_data = min(cfg["train"].get("n_data", 300), len(keep))
            idx = rng.choice(keep, size=n_data, replace=False)
            vals = u_ref[idx].copy()
            if noise:
                vals += noise * np.linalg.norm(u_ref, axis=1).mean() * rng.standard_normal(vals.shape)
            case = C.build_case(cfg)
            predict, _ = C.run_training(case, inverse=True, data_idx=idx, data_vals=vals, seed=s)
            u_pred, p_pred = predict()
            m, tau = C.evaluate(case, u_pred, p_pred)
            row = {"delta_over_R": delta, "seed": s, "n_data": n_data,
                   "E_u": m.get("E_u"), "E_tau": m.get("E_tau")}
            rows.append(row); print(row)

    os.makedirs("outputs", exist_ok=True)
    with open("outputs/expC_sparsity.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    C.save_outputs("expC_sparsity", {"rows": rows})
    print("\nwrote outputs/expC_sparsity.csv  (E_tau vs δ/R -> max tolerable cell-free thickness)")


if __name__ == "__main__":
    main()
