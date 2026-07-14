"""
Experiment B — eigenfunction-count (K) sensitivity, with near-wall focus (Week 5).

How many eigenfunctions are needed? Is accuracy non-monotonic (as in the 2D paper)?
What happens to wall-adjacent accuracy as K varies? Sweeps K, retrains (multi-seed),
records E_u, E_tau, and a near-wall E_tau band.

Run:
    PYTHONPATH=src python experiments/exp_B_ksweep.py --config configs/experimentB_ksweep.yaml
Output: outputs/expB_ksweep.csv + json (plot with any tool).
"""
import argparse
import csv
import os
import time
import numpy as np
import common as C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experimentB_ksweep.yaml")
    args = ap.parse_args()
    cfg = C.load_config(args.config)
    Ks = cfg["sweep"]["K_values"]
    seeds = cfg["sweep"].get("seeds", [0, 1, 2])
    C.banner(f"Experiment B — K sweep over {Ks}, seeds {seeds}")

    rows = []
    for K in Ks:
        cfg["eigen"]["K"] = K
        for s in seeds:
            t0 = time.time()
            case = C.build_case(cfg)
            predict, _ = C.run_training(case, seed=s)
            u_pred, p_pred = predict()
            m, tau = C.evaluate(case, u_pred, p_pred)
            dt = time.time() - t0
            row = {"K": K, "seed": s, "E_u": m.get("E_u"), "E_tau": m.get("E_tau"),
                   "div": m["div"], "sec": round(dt, 1)}
            rows.append(row)
            print(row)

    os.makedirs("outputs", exist_ok=True)
    with open("outputs/expB_ksweep.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    C.save_outputs("expB_ksweep", {"rows": rows})
    print("\nwrote outputs/expB_ksweep.csv  (plot E_u(K), E_tau(K); look for the sweet spot)")


if __name__ == "__main__":
    main()
