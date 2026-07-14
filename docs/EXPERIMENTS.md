# Running the experiments

All experiments read a YAML config from `configs/` and write JSON/CSV to `outputs/`.
Run from the repo root with `PYTHONPATH=src` so the `deltapinn3d` package is importable.

## Verification status (what's already proven)

The **numpy/scipy physics core is verified in CI** (17 passing tests, `pytest tests/`):

- 3D Laplace–Beltrami eigensolver reproduces the analytic unit-box Neumann spectrum
  (π² ≈ 9.8696) to **0.8%** with correct triple degeneracy — the encoding generalizes
  from 2D surfaces to a 3D volume.
- FEM stiffness/mass/gradient operators pass partition-of-unity, mass=volume, and
  linear-field-gradient checks.
- Bent-pipe and stenosis meshes match analytic volumes; wall normals are outward/unit.
- **Element-wise WSS extractor recovers the analytic Poiseuille WSS to 6.5% (n_r=6),
  4.2% (n_r=10), 2.7% (n_r=16)** — so the extractor is not the bottleneck; the network
  is. The full `evaluate()` pipeline returns E_u = 0 on the exact field (div ~1e-16).

The **PyTorch training loop** (`train.py`, `stokes.py`, experiment runners) is authored
and statically checked but must run where torch is installed — Colab (preinstalled) or
your RTX 3080. It is not exercised in CI because the sandbox has no torch.

## Dependencies

| Task | Needs |
|---|---|
| `pytest tests/`, mesh/eigen/metrics | numpy, scipy (that's it) |
| Experiments A, B, C, E (tube geometries) | + torch, pyyaml |
| Experiment D reference (bend/stenosis truth) | + FEniCSx (dolfinx) for the Taylor–Hood reference |
| Experiment F (chick mesh) | + meshio (+ the downloaded mesh) |

Local: `conda env create -f environment.yml`. Colab: `notebooks/01_week1-3_poiseuille_poc.ipynb`.

## Quick smoke test of the torch path

Once torch is available, do a fast sanity run (edit epochs down or just run A):

```bash
PYTHONPATH=src python experiments/exp_A_poiseuille.py --config configs/experimentA_poiseuille.yaml
```

Expect the loss components to fall and, after tuning, `E_u` and `E_tau` to approach the
Week-3 gate. If they don't on the first try, that's the experiment — not a code bug
(see the plan's "if a gate fails" note: stabilization, mesh, or loss weights).

## Experiment-by-experiment

### A — Poiseuille proof of concept (Week 3, CRITICAL gate)
```bash
PYTHONPATH=src python experiments/exp_A_poiseuille.py --config configs/experimentA_poiseuille.yaml
PYTHONPATH=src python experiments/exp_A_poiseuille.py --config configs/experimentA_poiseuille.yaml --inverse
```
Gate: `E_u < 5%` and `E_tau < 10%`. Output: `outputs/expA_*.json`.

### B — Eigenfunction-count (K) sensitivity (Week 5)
```bash
PYTHONPATH=src python experiments/exp_B_ksweep.py --config configs/experimentB_ksweep.yaml
```
Sweeps K = {5…120} × seeds. Output: `outputs/expB_ksweep.csv`. Plot `E_u(K)`, `E_tau(K)`;
look for the sweet spot and any non-monotonic rise at large K.

### C — Cell-free-layer data sparsity (Week 5)
```bash
PYTHONPATH=src python experiments/exp_C_sparsity.py --config configs/experimentC_sparsity.yaml
```
Removes data within a wall shell of thickness δ/R and measures WSS error vs δ.
Output: `outputs/expC_sparsity.csv`. This is the most biologically load-bearing result.

### D — Complex geometry (Week 6)
```bash
PYTHONPATH=src python experiments/exp_D_complex.py --config configs/experimentD_bend.yaml
PYTHONPATH=src python experiments/exp_D_complex.py --config configs/experimentD_stenosis.yaml
```
For E_u/E_tau you need a reference. Generate one with FEniCSx on a fine mesh
(`reference.fenicsx_stokes_reference`), save `u_ref`/`tau_ref` to an `.npz`, and point
`reference.npz` in the config at it. Without it, the runner still trains and saves the
predicted WSS map + physics residuals.

### E — Δ-PINN vs standard PINN (Week 7)
```bash
PYTHONPATH=src python experiments/exp_E_baseline.py --config configs/experimentE_baseline.yaml
```
Point `geometry` at cylinder (expect parity) then bend/stenosis (expect Δ-PINN to pull
ahead). Output: side-by-side metrics + WSS-error ratio.

### F — Chick-lumen scale test (Week 8)
```bash
# download the Giesbrecht et al. mesh from UNC Dataverse, set geometry.path, then:
PYTHONPATH=src python experiments/exp_F_chick_scale.py --config configs/experimentF_chick.yaml --eigen-only
PYTHONPATH=src python experiments/exp_F_chick_scale.py --config configs/experimentF_chick.yaml
```
Pipeline/scalability + plausibility only — no accuracy claim (that rests on A–D). For
≥100k-element meshes, switch the eigensolve to SLEPc/FEniCSx (see `reference.py` notes).

## Reproducibility

Every runner takes `--seed`; sweeps run multiple seeds. Eigenpairs are cached under
`outputs/cache/` keyed by mesh+K, so re-runs skip the eigensolve. Configs are the single
source of truth — commit a config alongside any result you report.
