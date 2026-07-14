"""
Experiment A — Poiseuille proof of concept (Week 3, the CRITICAL gate).

Does the 3D LB encoding + Stokes Δ-PINN recover the parabolic profile and the
analytic wall shear stress (G*R/2) on a straight tube?

Run:
    PYTHONPATH=src python experiments/exp_A_poiseuille.py --config configs/experimentA_poiseuille.yaml
Optional: --inverse  (seed sparse interior "RBC" data instead of pure forward)
Gate: E_u < 5% and E_tau < 10%.
"""
import argparse
import numpy as np
import common as C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experimentA_poiseuille.yaml")
    ap.add_argument("--inverse", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = C.load_config(args.config)
    C.banner(f"Experiment A — Poiseuille  ({'inverse' if args.inverse else 'forward'})")
    case = C.build_case(cfg)
    print(f"mesh: {len(case['nodes'])} nodes, {len(case['tets'])} tets, K={cfg['eigen']['K']}")

    data_idx = data_vals = None
    if args.inverse:
        # sample sparse interior velocity from the analytic field (synthetic RBC tracks)
        u_ref, _ = C.reference_field(case)
        rng = np.random.default_rng(args.seed)
        n_data = cfg["train"].get("n_data", 200)
        data_idx = rng.choice(len(case["nodes"]), size=n_data, replace=False)
        data_vals = u_ref[data_idx]

    predict, hist = C.run_training(case, inverse=args.inverse,
                                   data_idx=data_idx, data_vals=data_vals, seed=args.seed)
    u_pred, p_pred = predict()
    m, tau = C.evaluate(case, u_pred, p_pred)
    gates = C.check_gates(m, cfg)

    print("\nmetrics:", {k: round(v, 4) for k, v in m.items()})
    print("gates  :", gates)
    C.save_outputs(f"expA_{'inverse' if args.inverse else 'forward'}_seed{args.seed}",
                   {"metrics": m, "gates": gates, "history": hist})


if __name__ == "__main__":
    main()
