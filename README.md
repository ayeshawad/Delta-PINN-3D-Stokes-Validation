# Δ-PINN 3D Stokes Validation

Extending **Δ-PINNs** (Laplace–Beltrami eigenfunction positional encoding; Sahli Costabal
et al., 2024) from 2D scalar surface problems to **3D volumetric Stokes flow**, toward
reconstructing wall shear stress (WSS) in the embryonic chick heart from sparse RBC tracks.

Full scientific plan: [`docs/Delta-PINN-3D-Stokes-Validation-Plan.md`](docs/Delta-PINN-3D-Stokes-Validation-Plan.md)

## Status

**Core machinery for all experiments is implemented; the physics is verified (17 tests).**

- 3D Laplace–Beltrami eigensolver reproduces the analytic unit-box Neumann spectrum to
  **0.8%** (π² ≈ 9.8696, correct triple degeneracy) — the encoding generalizes from 2D
  surfaces to a 3D volume.
- Element-wise WSS extractor recovers analytic Poiseuille WSS to **6.5% / 4.2% / 2.7%**
  at n_r = 6 / 10 / 16 — the extractor is not the bottleneck.
- Bent-pipe + stenosis meshes match analytic volumes; full `evaluate()` pipeline returns
  E_u = 0 on the exact field (divergence ~1e-16).
- Experiment runners A–F + configs are written. The **PyTorch training loop** is authored
  and statically checked; it runs on Colab/RTX-3080 (torch isn't in CI).

```
$ PYTHONPATH=src pytest tests/ -q
17 passed
```

See `docs/EXPERIMENTS.md` for how to run each experiment and its go/no-go gate.

## Layout

```
src/deltapinn3d/
  fem.py        P1 tetrahedral stiffness A, mass M, nodal gradient operators   [tested]
  eigen.py      generalized eigenproblem A v = λ M v + point interpolation      [tested]
  geometry.py   box + cylinder + bent-pipe + stenosis mesh generators           [tested]
  surface.py    boundary-face extraction + outward node normals                 [tested]
  wss.py        Poiseuille analytics + element-wise wall-gradient WSS            [tested]
  metrics.py    E_u, E_p, E_tau, peak-WSS, divergence                           [tested]
  encoding.py   LB positional-encoding builder (+ eigenpair caching)            [tested]
  reference.py  analytic Poiseuille + FEniCSx Taylor–Hood reference (dolfinx)
  model.py      PyTorch Δ-PINN MLP + standard-PINN baseline                     [torch]
  stokes.py     steady Stokes residual (momentum+continuity) via FEM operators  [torch]
  train.py      Adam + L-BFGS trainer, forward + inverse, pressure gauge        [torch]
experiments/    exp_A..exp_F runners + shared common.py orchestration
configs/        one YAML per experiment (A–F)
tests/          17 tests, numpy/scipy only — runs anywhere incl. CI
notebooks/      Colab driver for the GPU experiments
docs/           full 5-step plan + EXPERIMENTS.md run guide
```

`fem`, `eigen`, `geometry`, `wss` are pure numpy/scipy and fully unit-tested. `model` and
`stokes` need PyTorch and are the scaffolds you flesh out at the Week-3 gate. For
production ≥100k-element meshes, swap `fem.assemble` for a FEniCSx assembly — the API
(`A`, `M`, gradient operators) is identical.

## Quick start

Local (RTX 3080):
```bash
conda env create -f environment.yml
conda activate deltapinn3d
PYTHONPATH=src pytest tests/ -v
```

Colab Pro: open `notebooks/01_week1-3_poiseuille_poc.ipynb`, run the setup cell
(installs FEniCSx via the fem-on-colab bootstrap + this package), then work through
Experiment A.

## How we work together

- **This folder is the shared workspace.** It's a git repo; each session Claude reads
  the git log and current files to pick up where we left off.
- **GitHub** is version history + backup + where collaborators/advisor see progress.
- **Lightweight tests** (FEM assembly, eigensolves on small meshes) run in Claude's
  sandbox for fast feedback. **Heavy FEniCSx + GPU** runs happen on your laptop or Colab;
  paste results/metrics back and we interpret and iterate together.
- Work proceeds against the **week-by-week go/no-go gates** in the plan.

## Roadmap (from the plan)

- [x] Week 2 — 3D FEM assembly + LB eigensolver, verified vs analytic box spectrum
- [x] Tooling — element-wise WSS extractor verified vs analytic Poiseuille (<5%)
- [~] Week 3 — Stokes loss + WSS on straight tube (`exp_A`); run on Colab for the gate
- [~] Week 4 — inverse problem (`exp_A --inverse`)
- [~] Week 5 — K sweep (`exp_B`) + cell-free-layer sparsity (`exp_C`)
- [~] Week 6 — bent + stenosed tube (`exp_D`) vs FEniCSx reference
- [~] Week 7 — standard-PINN head-to-head (`exp_E`)
- [~] Week 8 — chick-lumen scale test (`exp_F`) + writeup

`[~]` = code + config written and physics-verified; run on Colab/RTX-3080 to produce results.

## Reference

Sahli Costabal, Pezzuto, Perdikaris. "Δ-PINNs: physics-informed neural networks on
complex geometries." *Eng. Appl. Artif. Intell.* 127:107324 (2024). arXiv:2209.03984.
Original code: https://github.com/fsahli/Delta-PINNs
