# Δ-PINN 3D Stokes Validation

Extending **Δ-PINNs** (Laplace–Beltrami eigenfunction positional encoding; Sahli Costabal
et al., 2024) from 2D scalar surface problems to **3D volumetric Stokes flow**, toward
reconstructing wall shear stress (WSS) in the embryonic chick heart from sparse RBC tracks.

Full scientific plan: [`docs/Delta-PINN-3D-Stokes-Validation-Plan.md`](docs/Delta-PINN-3D-Stokes-Validation-Plan.md)

## Status

**Week-2 core machinery is implemented and verified.** The 3D Laplace–Beltrami
eigensolver reproduces the analytic Neumann spectrum of the unit box to **0.8%**
(first eigenvalue π² ≈ 9.8696; FEM = 9.949, with the correct triple degeneracy),
confirming the LB positional encoding generalizes from 2D surfaces to a 3D volume.

```
$ PYTHONPATH=src pytest tests/ -v
9 passed
```

## Layout

```
src/deltapinn3d/
  fem.py        P1 tetrahedral stiffness A, mass M, nodal gradient operators   [tested]
  eigen.py      generalized eigenproblem A v = λ M v + point interpolation      [tested]
  geometry.py   dependency-free box + cylinder mesh generators                  [tested]
  wss.py        Poiseuille analytics + WSS extraction from nodal velocity       [tested]
  model.py      PyTorch Δ-PINN MLP (input = eigenfunctions) + standard-PINN baseline
  stokes.py     steady Stokes residual (momentum + continuity) via FEM operators
tests/          pytest suite (numpy/scipy only — runs anywhere, incl. CI)
configs/        experiment configs (Experiment A ready)
notebooks/      Colab notebooks for GPU runs (Week 1–3)
docs/           full 5-step validation plan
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
- [ ] Week 3 — Stokes loss + WSS on straight tube; **critical gate** E_u<5%, E_τ<10%
- [ ] Week 4 — inverse problem (sparse RBC data)
- [ ] Week 5 — K sweep + cell-free-layer data-sparsity study
- [ ] Week 6 — bent + stenosed tube vs FEM reference
- [ ] Week 7 — standard-PINN head-to-head
- [ ] Week 8 — scale test on Giesbrecht chick-lumen mesh + writeup

## Reference

Sahli Costabal, Pezzuto, Perdikaris. "Δ-PINNs: physics-informed neural networks on
complex geometries." *Eng. Appl. Artif. Intell.* 127:107324 (2024). arXiv:2209.03984.
Original code: https://github.com/fsahli/Delta-PINNs
