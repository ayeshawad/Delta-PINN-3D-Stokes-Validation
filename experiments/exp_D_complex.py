"""
Experiment D — complex geometry: bent pipe (Dean) and stenosed tube (Week 6).

Does the advantage survive real geometric complexity, and does WSS match a
high-fidelity FEM reference where it varies sharply (throat / inner bend)?

Reference: no closed form -> supply a FEniCSx Taylor–Hood reference as an .npz
(reference.npz path in the config), or run reference.fenicsx_stokes_reference on a
fine mesh first. Without a reference, the script still trains and reports physics
residuals + saves the predicted WSS map for later comparison.

Run:
    PYTHONPATH=src python experiments/exp_D_complex.py --config configs/experimentD_bend.yaml
    PYTHONPATH=src python experiments/exp_D_complex.py --config configs/experimentD_stenosis.yaml
"""
import argparse
import numpy as np
import common as C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    cfg = C.load_config(args.config)
    C.banner(f"Experiment D — {cfg['geometry']['type']}")
    case = C.build_case(cfg)
    print(f"mesh: {len(case['nodes'])} nodes, {len(case['tets'])} tets, K={cfg['eigen']['K']}")

    predict, hist = C.run_training(case, seed=args.seed)
    u_pred, p_pred = predict()
    m, tau = C.evaluate(case, u_pred, p_pred)
    gates = C.check_gates(m, cfg)
    print("\nmetrics:", {k: round(v, 4) for k, v in m.items()})
    print("gates  :", gates)
    if "E_u" not in m:
        print("(no reference field found — provide reference.npz for E_u/E_tau; "
              "WSS map saved for later comparison)")

    wall_idx = np.where(case["wall"])[0]
    C.save_outputs(f"expD_{cfg['geometry']['type']}_seed{args.seed}",
                   {"metrics": m, "gates": gates,
                    "wss_wall_nodes": wall_idx.tolist(),
                    "wss_pred": tau.tolist(), "history": hist})


if __name__ == "__main__":
    main()
