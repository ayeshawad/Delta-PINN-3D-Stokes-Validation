"""
Experiment E — Δ-PINN vs standard PINN head-to-head (Week 7).

Runs the SAME geometry/data/budget with (a) LB eigenfunction encoding and
(b) raw (x,y,z) coordinates. Reports side-by-side E_u, E_tau, convergence, time.
Hypothesis: parity on the straight tube, growing Δ-PINN advantage on bend/stenosis
where geodesic ≠ Euclidean.

Run (point --config at any geometry config):
    PYTHONPATH=src python experiments/exp_E_baseline.py --config configs/experimentE_baseline.yaml
"""
import argparse
import time
import numpy as np
import common as C


def run_variant(cfg, input_coords, seed):
    t0 = time.time()
    case = C.build_case(cfg)
    predict, hist = C.run_training(case, input_coords=input_coords, seed=seed)
    u_pred, p_pred = predict()
    m, tau = C.evaluate(case, u_pred, p_pred)
    m["sec"] = round(time.time() - t0, 1)
    m["final_loss"] = hist["total"][-1]
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experimentE_baseline.yaml")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    cfg = C.load_config(args.config)
    C.banner(f"Experiment E — Δ-PINN vs standard PINN on {cfg['geometry']['type']}")

    delta = run_variant(cfg, input_coords=False, seed=args.seed)
    std = run_variant(cfg, input_coords=True, seed=args.seed)
    print("\nΔ-PINN :", {k: round(v, 4) for k, v in delta.items()})
    print("std PINN:", {k: round(v, 4) for k, v in std.items()})
    if "E_tau" in delta and "E_tau" in std and std["E_tau"]:
        print(f"\nWSS-error ratio (std / Δ) = {std['E_tau']/max(delta['E_tau'],1e-9):.1f}x")
    C.save_outputs(f"expE_{cfg['geometry']['type']}_seed{args.seed}",
                   {"delta_pinn": delta, "standard_pinn": std})


if __name__ == "__main__":
    main()
