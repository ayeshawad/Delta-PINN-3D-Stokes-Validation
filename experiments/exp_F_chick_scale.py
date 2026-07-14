"""
Experiment F — scale test on the real chick-lumen mesh (Week 8).

Can the pipeline assemble LB matrices and solve the eigenproblem on a ≥100k-element
second-order tet mesh, and does a short training run produce a plausible WSS map?
This is a PIPELINE / SCALABILITY test — there is no analytic reference, so accuracy
is NOT claimed here (that rests on Experiments A–D).

Prereqs: a tetrahedral mesh file (.msh/.vtu/.xdmf) from UNC Dataverse (Giesbrecht
et al.). Point configs/experimentF_chick.yaml geometry.path at it.

Run:
    PYTHONPATH=src python experiments/exp_F_chick_scale.py --config configs/experimentF_chick.yaml
"""
import argparse
import time
import numpy as np
import common as C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experimentF_chick.yaml")
    ap.add_argument("--eigen-only", action="store_true",
                    help="stop after the eigensolve (scalability check only)")
    args = ap.parse_args()
    cfg = C.load_config(args.config)
    C.banner("Experiment F — chick-lumen scale test")

    t0 = time.time()
    case = C.build_case(cfg)
    t_assemble = time.time() - t0
    print(f"mesh: {len(case['nodes'])} nodes, {len(case['tets'])} tets")
    print(f"assembly + eigensolve (K={cfg['eigen']['K']}): {t_assemble:.1f} s")
    print(f"eigenvalues[:5] = {np.round(case['evals'][:5], 4)}")

    payload = {"n_nodes": len(case["nodes"]), "n_tets": len(case["tets"]),
               "K": cfg["eigen"]["K"], "assemble_eigsolve_sec": round(t_assemble, 1),
               "evals_head": case["evals"][:10].tolist()}

    if not args.eigen_only:
        t1 = time.time()
        predict, hist = C.run_training(case, seed=0)
        u_pred, p_pred = predict()
        m, tau = C.evaluate(case, u_pred, p_pred)
        payload.update({"train_sec": round(time.time() - t1, 1),
                        "wss_median": float(np.median(tau)),
                        "wss_peak": float(np.max(tau)), "div": m["div"]})
        print("WSS map: median={:.4g} peak={:.4g}  div={:.3g}".format(
            np.median(tau), np.max(tau), m["div"]))

    C.save_outputs("expF_chick_scale", payload)
    print("\nNOTE: pipeline/scalability test only — no accuracy claim (see A–D).")


if __name__ == "__main__":
    main()
