# Extending Δ-PINNs to 3D Volumetric Stokes Flow: A Summer Validation Study

**Author:** Ayesh (UNC BBSP, incoming Fall 2026)
**Prepared:** July 2026
**Goal:** Determine — before rotations and before touching any biology — whether Δ-PINNs (Laplace–Beltrami eigenfunction positional encoding) extend from the 2D scalar surface problems of the original paper to **3D volumetric Stokes flow** (vector velocity + scalar pressure), so that the method can later reconstruct wall shear stress (WSS) in the embryonic chick heart from sparse in-vivo RBC velocity tracks.

**Reference method:** Sahli Costabal, Pezzuto, Perdikaris, "Δ-PINNs: physics-informed neural networks on complex geometries," *Engineering Applications of Artificial Intelligence* 127:107324 (2024); arXiv:2209.03984; code at https://github.com/fsahli/Delta-PINNs.

---

## Contents

- [Step 1 — The Δ-PINN method, in full](#step-1)
- [Step 2 — 3D Stokes test geometries with known solutions](#step-2)
- [Step 3 — The validation experiment series](#step-3)
- [Step 4 — What you must implement to go from 2D-surface to 3D-volume](#step-4)
- [Step 5 — Concrete 8-week plan with go/no-go gates](#step-5)
- [Sources](#sources)

---

<a name="step-1"></a>
## Step 1 — The Δ-PINN method, in full

### 1.1 The problem the method solves

A standard PINN feeds Cartesian coordinates `(x, y, z)` into an MLP and enforces a PDE residual via automatic differentiation. On complex geometries this fails because Euclidean distance in the embedding space is not the geodesic (intrinsic) distance on/inside the domain: two points that are close in `(x, y, z)` may be far apart along the actual material, so the network is forced to learn a function with a discontinuity-like structure that it cannot represent smoothly. The coil example in the paper (Figure 1) is the canonical illustration — turns of the coil are Euclidean-near but geodesically-far.

Δ-PINNs replace the coordinate input with a **learned-geometry positional encoding**: the first `K` eigenfunctions of the Laplace–Beltrami (LB) operator of the domain, evaluated at each point. Points that are close *in the geometry* stay close in the encoding space. The LB spectrum characterizes a shape up to isometry (this is the classical "shape-DNA" result in shape analysis), so a handful of low eigenfunctions is a compact, intrinsic coordinate system for the domain.

### 1.2 The eigenvalue problem (exact formulation)

The LB eigenfunctions solve the Helmholtz/eigenvalue problem `−Δφ = λφ` with natural (Neumann) boundary conditions. Discretized with **finite elements** on the mesh, this becomes the **generalized symmetric eigenvalue problem**

```
A vₖ = λₖ M vₖ,    k = 1 … K
```

where, with FEM basis (shape) functions `Nᵢ`:

- **A** = stiffness matrix, `Aᵢⱼ = ∫_Ω ∇Nᵢ · ∇Nⱼ dΩ`  (sparse, symmetric positive semi-definite)
- **M** = mass matrix, `Mᵢⱼ = ∫_Ω Nᵢ Nⱼ dΩ`  (sparse, symmetric positive definite; may be lumped to diagonal)
- `vₖ` = nodal values of the k-th eigenfunction; `λₖ` = k-th eigenvalue (`0 = λ₁ ≤ λ₂ ≤ …`).

The first eigenpair is trivial (`λ₁ = 0`, `φ₁ = const`) and is usually dropped. Eigenfunctions are **M-orthonormal**: `vⱼᵀ M vₖ = δⱼₖ`. Because `A` is only PSD, you solve in **shift-invert mode** around `σ = 0` to pull out the *smallest* eigenvalues efficiently (see §4.2). The eigenfunctions are then interpolated to arbitrary query points (collocation points, data points) via the element shape functions / barycentric coordinates.

Crucially for you: the paper states the domain may be `d = 2, 3` — an **open bounded domain in ℝᵈ or a d-dimensional manifold**. Nothing in the eigenvalue formulation is intrinsically 2D. The 3D-volume machinery is the *same* generalized eigenproblem, just with **tetrahedral** stiffness/mass matrices instead of triangular ones. This is the single most important fact motivating the whole study: the math generalizes; what is unproven is whether it *works well* for a coupled vector PDE and specifically near the wall.

### 1.3 How eigenfunctions are used as network input

The network is an ordinary MLP:

```
input:   Φ(x) = [φ₁(x), φ₂(x), …, φ_K(x)]     (K-vector, the positional encoding)
network: û = MLP_θ(Φ(x))
output:  the physical field(s) at x
```

For the original scalar problems the output is a single scalar (e.g. activation time for Eikonal, temperature for heat). `Φ(x)` for a collocation point is obtained by FEM-interpolating the nodal eigenvector `vₖ` at `x`. Note the eigenfunctions are computed **once, offline**, before training — they are fixed features, not learned.

### 1.4 How the physics loss is implemented — the key architectural subtlety

Because the eigenfunctions are only known as FEM fields on the mesh (not as closed-form functions of `x`), **you lose the ability to autodiff the network output with respect to physical coordinates**. The paper is explicit about this. Instead, spatial differential operators acting on the network output are computed with **finite elements**:

1. Evaluate the network at **every mesh node** → nodal vector `û = MLP_θ(Φ(nodes))`.
2. Apply precomputed FEM operators to those nodal values to get derivatives:
   - Gradient: `∇û ≈ G û`, where `G` is the FEM gradient/derivative operator (per-element, or nodally-projected via `M⁻¹ Bₓ`).
   - Laplacian (weak form): `Δû ≈ −M⁻¹ A û` (the stiffness matrix *is* the weak Laplacian; the mass-matrix inverse maps back to nodal values; mass-lumping makes `M⁻¹` trivial).
3. Form the PDE residual from these FEM-computed derivatives and penalize its `L²` norm at collocation points.

So a Δ-PINN is really a **hybrid FEM–NN**: the NN provides a smooth, mesh-free *function* over the geometry (parameterized by intrinsic coordinates), and FEM provides the *differential operators*. This is the piece you will extend from scalar operators to the Stokes vector system, and it is genuinely convenient — the same `A`, `M`, and gradient operators you assembled for the eigenproblem are exactly what you need for the Stokes residual.

The total loss has the usual PINN structure:

```
L(θ) = w_data · L_data + w_pde · L_pde + w_bc · L_bc
      = w_data · (1/N)Σ|û(xᵢ) − uᵢ|²
      + w_pde  · (1/N_c)Σ|N[û]|²
      + w_bc   · (1/N_b)Σ|B[û] − g|²
```

### 1.5 Training procedure

- Framework: **JAX** (the repo's `jaxpinns/` folder; notebooks `Laplace-PINN-coil.ipynb`, `Laplace-PINN-heat.ipynb`). `Mesh.py` handles mesh I/O, FEM assembly, and the eigensolve.
- Optimizer: **Adam** for the bulk of training, commonly followed by **L-BFGS** for a fine-tuning phase (standard PINN recipe).
- Fixed features: eigenfunctions computed once up front; only MLP weights `θ` are trained.
- Network: a small **fully-connected MLP** (a few hidden layers, `tanh` activations) — the whole point is that the hard geometric work is done by the encoding, so the network itself stays modest.

### 1.6 Critical hyperparameters

| Hyperparameter | Role | Paper's finding / guidance |
|---|---|---|
| **K** (number of eigenfunctions) | Size/expressiveness of the intrinsic coordinate space | The single most important knob. Too few → the encoding cannot resolve the target field. Too many → high-index eigenfunctions are increasingly **poorly approximated by FEM** (high spatial frequency on a finite mesh) and inject noise. The paper reports a **sweet spot** and **non-monotonic** sensitivity; ~50 eigenfunctions worked well for the coil. K is problem- and mesh-dependent. |
| **Loss weights** `w_data`, `w_pde`, `w_bc` | Balance data vs physics vs BC | Standard PINN sensitivity; the appendix studies the effect of the PDE-loss weight. Expect to tune, or use gradient-based adaptive weighting. |
| **Network depth/width** | Capacity | Kept small; the encoding does the heavy lifting. |
| **Mesh resolution** | Sets FEM accuracy of both eigenfunctions and operators | Eigenfunction fidelity (especially high modes) and operator accuracy are tied to mesh quality/resolution. |

### 1.7 Known failure modes / limitations stated by the authors

- **Loss of autodiff** → all spatial operators come from FEM, so solution accuracy is **capped by mesh resolution and quality**, not by the network.
- **High-frequency eigenfunctions are poorly resolved** on a given mesh; adding more `K` eventually hurts.
- **Cost of the eigensolve** grows with mesh size and `K` (though it is a one-time offline cost).
- **Boundary conditions are soft** (penalty terms), not exactly imposed.
- Original validation is limited to **2D surfaces and scalar PDEs** — vector fields, coupled systems (like Stokes' velocity–pressure coupling), and **volumetric** domains are untested. That gap is your thesis-enabling contribution.

### 1.8 Prior art / has anyone already done the 3D extension?

Checked as of July 2026:

- The **original authors explicitly list 3D solid/volumetric domains as future work** ("expand to 3D solid geometries for which eigenfunctions of the Laplace operator can be computed") — i.e. they had not published it.
- The **repo itself** ships only 2D-surface notebooks (coil, heat sink/bunny); 8 commits, no volumetric Stokes example, no releases.
- Follow-on literature (e.g. a 2026 *ScienceDirect* "fast parametric 3D PINN for fluid flows in complex geometries," and 2025 Navier–Stokes-in-complex-geometry PINN papers) works the same *problem space* but via different mechanisms (parametric encodings, geometry-aware sampling) — **not** LB-eigenfunction positional encoding for volumetric Stokes with wall-resolved WSS.

**Conclusion:** the specific thing you want to prove — **LB-eigenfunction Δ-PINNs for 3D volumetric Stokes flow with wall-resolved WSS extraction** — is, to the best of a July-2026 search, **unpublished and undemonstrated**. That is exactly why a careful validation study on known solutions is worth a summer: you are de-risking a genuinely novel methodological claim before staking a thesis on it.

---

<a name="step-2"></a>
## Step 2 — 3D Stokes test geometries with known solutions

You need cases where the exact (or high-fidelity FEM) velocity field **and WSS** are known, so error is unambiguous. Ranked from gold-standard-analytical to benchmark-with-reference.

### 2.1 Straight circular tube — Hagen–Poiseuille (GOLD STANDARD, analytical)

- **Geometry:** cylinder, radius `R`, length `L`. Trivial to mesh (gmsh one-liner or `pygmsh`), fully parametric.
- **Analytical solution (steady, `Re → 0`):**
  - Axial velocity `u_z(r) = (ΔP)/(4μL) · (R² − r²)`, all other components zero.
  - Centerline max `U_max = ΔP R²/(4μL)`.
  - **Wall shear stress** `τ_w = μ |du_z/dr|_{r=R} = ΔP·R/(2L) = 4μ U_mean/R = μ U_max · 2/R`. This is your ground-truth number to hit.
- **Why first:** every quantity is closed-form; it isolates "does the LB encoding parameterize a 3D volume correctly and does the Stokes residual converge?" from all geometric complexity. If Δ-PINN cannot nail Poiseuille WSS, nothing downstream matters.
- **Mesh:** self-generated tetrahedral mesh (P1 or P2). No download needed.

### 2.2 Curved tube / bent pipe — Dean flow (secondary-flow test)

- **Geometry:** torus-segment (90° or 180° bend) of pipe radius `a`, bend radius `Rc`; Dean number `De = Re·√(a/Rc)`.
- **Reference:** in the Stokes limit there is a known **leading-order secondary-flow (Dean) structure**; more practically you generate a **high-fidelity FEM reference** (FEniCSx Taylor–Hood, very fine mesh) as truth. This tests whether the LB encoding handles **curvature-induced geodesic ≠ Euclidean** effects in a *volume* — the 3D analogue of the coil that motivated the whole method.
- **Mesh:** self-generated (parametric bend), or from any pipe-bend CFD tutorial mesh.

### 2.3 Stenosed / constricted tube (cardiovascular benchmark shape)

- **Geometry:** axisymmetric cosine-shaped constriction (e.g. 50%–75% area reduction), a standard idealized-stenosis benchmark widely used in cardiovascular CFD.
- **Reference:** high-fidelity FEM (Taylor–Hood) reference solution; analytical lubrication-theory approximation for mild constrictions as a sanity check. Tests **spatially varying WSS with a sharp peak at the throat** — directly analogous to WSS hotspots in the developing heart.
- **Mesh:** parametric (radius as a function of `z`), self-generated; or reuse a published idealized-stenosis mesh.

### 2.4 FDA benchmark nozzle (community-standard geometry + public data)

- **Geometry:** the **FDA Critical Path "nozzle"** — gradual conical contraction → narrow throat → sudden expansion. Fully specified dimensions; the reference geometry and multi-lab **PIV velocity data** are public.
- **Data:** experimental procedure and inter-laboratory mean-velocity data at the FDA CFD site (`fdacfd.nci.nih.gov`) and the NCIphub FDA_CFD wiki.
- **Important caveat (be honest in the writeup):** the FDA nozzle was designed for **throat Reynolds numbers 500–6500** (laminar→transitional→turbulent), *not* the Stokes regime (`Re ≈ 0.05–2`, `Womersley α ≈ 0.4`) of your embryonic-heart application. So do **not** use the published FDA velocity data as your Stokes reference. Use the **FDA geometry** (well-known, non-trivial, reproducible), impose a low-`Re` Stokes flow, and compare against **your own fine-mesh FEM Stokes solution** on that geometry. Its value here is "a recognizable, non-idealized geometry that reviewers trust," not its high-Re dataset.

### 2.5 Womersley flow (only if you later add pulsatility)

- **Geometry:** straight cylinder again; the difference is **oscillatory** driving.
- **Analytical solution:** the classic **Womersley** solution in terms of Bessel functions of complex argument, parameterized by the Womersley number `α = R√(ω/ν)`. Your regime `α ≈ 0.4` is deeply quasi-static (nearly parabolic-in-phase), so this is a **stretch-goal** validation of unsteady handling, not core. Steady Stokes is the right scope for the summer; keep Womersley as an optional Week-8 extension.

### 2.6 Embryonic cardiac geometry (the eventual target — do NOT validate on it)

- The collaborator's tetrahedral chick-lumen meshes (Giesbrecht/UNC group; the 2025 PLOS ONE "anatomically informed CFD for hemodynamics in the developing heart" line of work) are the **application** mesh, on UNC Dataverse. Use it only as a **geometric stress-test of the pipeline** (can you assemble LB matrices and solve the eigenproblem on a ≥100k-element second-order tet mesh, and does the trained network produce a *plausible* WSS map?). You cannot validate accuracy on it — there is no analytical WSS. Accuracy claims must rest on §2.1–2.4.

### Geometry summary table

| # | Geometry | Reference solution | WSS known? | Mesh source | Role |
|---|---|---|---|---|---|
| 1 | Straight tube (Poiseuille) | Analytical | Yes, closed-form | Self-gen | Gold-standard proof of concept |
| 2 | Bent pipe (Dean) | Fine FEM (+ asymptotic) | From FEM | Self-gen | Curvature / geodesic test |
| 3 | Stenosed tube | Fine FEM (+ lubrication) | From FEM | Self-gen | Peak-WSS / hotspot test |
| 4 | FDA nozzle | Your own fine FEM (Stokes) | From FEM | Public geometry | Recognizable non-idealized shape |
| 5 | Womersley cylinder | Analytical (Bessel) | Closed-form | Self-gen | Optional unsteady stretch goal |
| 6 | Chick cardiac lumen | none (application) | no | UNC Dataverse | Pipeline scale test only |

---

<a name="step-3"></a>
## Step 3 — The validation experiment series

Design principle: each experiment answers **one** question and has a **quantitative pass criterion**. Everything is measured against known/reference WSS. Global metric = relative `L²` error of the velocity field; headline metric = **relative error of WSS on wall elements**, because WSS is the thesis deliverable and is the hardest thing to get right (it is a *near-wall gradient*, the most error-prone quantity).

**Common evaluation metrics (use everywhere):**
- Velocity field: `E_u = ‖û − u_ref‖₂ / ‖u_ref‖₂` over interior nodes.
- Pressure: `E_p` (up to an additive constant — fix the gauge before comparing).
- **WSS:** `E_τ = ‖τ̂_w − τ_ref‖₂ / ‖τ_ref‖₂` over wall faces, plus max/peak WSS error.
- Divergence: `‖∇·û‖` (incompressibility residual) as an internal consistency check.

### Experiment A — Proof of concept: Poiseuille in a straight tube

**Question:** Do the LB eigenfunctions correctly encode a 3D *volume*, does the Stokes Δ-PINN converge to the parabolic profile, and does wall WSS match the analytical value?

**Setup:**
- Geometry: cylinder `R = 1`, `L = 5` (nondimensional), tetrahedral mesh, ~20–50k elements, P2.
- Assemble `A`, `M`, gradient operators; solve for `K` eigenfunctions (start `K = 40`).
- Governing: steady Stokes `∇p = μ∇²u`, `∇·u = 0`; drive with pressure BC (`p_in`, `p_out`) or a body force; no-slip `u = 0` on the wall.
- Training data: to first isolate the *forward* capability, provide **no interior data** and solve as a pure forward BVP (physics + BC only). Then repeat as an **inverse** problem seeded with sparse synthetic "RBC" velocity samples (mimicking the eventual use case).

**Measure:** `E_u`, `E_p`, `E_τ`, incompressibility residual; visual overlay of predicted vs analytical `u_z(r)` at several cross-sections; WSS around the wall circumference (should be constant `= ΔP R/2L`).

**Pass / go criterion:** `E_u < 5%` **and** `E_τ < 10%` on at least one `K`. This is the gate for the entire project — if Poiseuille WSS cannot be recovered, **stop and reconsider the method** rather than proceeding to harder geometries.

### Experiment B — Eigenfunction-count (`K`) sensitivity, with near-wall focus

**Question:** How many eigenfunctions are needed? Is accuracy non-monotonic as in the 2D case? What specifically happens to *wall-adjacent* accuracy as `K` varies?

**Setup:** Fix Experiment-A geometry/solution. Sweep `K ∈ {5, 10, 20, 30, 40, 60, 80, 120, 200}`. For each `K`: retrain (multiple seeds, ≥3, to separate `K`-effect from optimization noise), record `E_u`, `E_τ`, and a **near-wall-only** error `E_τ`(band within one element of the wall).

**Measure / deliverable:** curves of `E_u(K)` and `E_τ(K)`; identify the sweet spot and whether error rises again at large `K` (expected, from FEM under-resolution of high modes). Separately plot **near-wall error vs K** — the novel question is whether the intrinsic encoding resolves the boundary layer differently from the bulk. Also record eigen-solve wall-clock vs `K`.

**Pass / go criterion:** existence of a clear, reproducible `K` range where `E_τ < 10%`; a documented, explainable `K*`. (No hard stop — this is characterization — but a *monotone-worsening* or *never-good* curve is a red flag to escalate.)

### Experiment C — Data sparsity & the cell-free (Fahraeus–Lindqvist) layer

**Question:** RBC tracking data is depleted near the wall (cell-free layer). How much does WSS accuracy degrade as a wall-adjacent data-free band widens — and can the physics loss compensate?

**Setup:** Inverse problem on the straight tube (known WSS). Start with dense interior synthetic velocity data. Then **remove all data within a shell of thickness `δ`** from the wall, sweeping `δ / R ∈ {0, 0.02, 0.05, 0.10, 0.15, 0.20}` (spanning realistic cell-free-layer fractions). Optionally add measurement noise (e.g. 5–10% Gaussian) to mimic real tracks. Keep the physics + no-slip BC loss active (this is what should let the network extrapolate the gradient into the data-void near the wall).

**Measure:** `E_τ` (and peak-WSS error) as a function of `δ`. This directly quantifies the **biological feasibility** of the eventual experiment: it tells you the maximum tolerable cell-free-layer thickness for a target WSS accuracy, which is a genuinely useful number for the thesis proposal.

**Pass / go criterion:** `E_τ` stays `< 15–20%` up to a `δ` at least as large as the physiological cell-free layer fraction you expect. If WSS collapses the moment near-wall data is removed, that is a **critical finding** (it would mean the method can't do the inverse problem you need) — report it prominently; it changes the thesis risk profile.

### Experiment D — Complex geometry (bent, then stenosed tube)

**Question:** Does the advantage survive real geometric complexity, and does WSS match FEM where it varies sharply?

**Setup:** Repeat A/B on (i) the bent pipe and (ii) the stenosed tube, using fine-mesh FEniCSx Taylor–Hood solutions as reference. Use the `K*` learned in B as a starting point; re-do a coarse `K` sweep since spectral complexity is geometry-dependent.

**Measure:** `E_u`, `E_τ` vs FEM; **spatial WSS maps** (predicted vs reference) with special attention to the **peak WSS at the throat / inner bend**; secondary-flow structure for the bend.

**Pass / go criterion:** `E_τ < 15%` globally and peak-WSS error `< 20%`. This is the gate to declaring "3D volumetric Stokes Δ-PINN works on cardiac-relevant shapes."

### Experiment E — Head-to-head vs standard PINN (does the encoding actually help?)

**Question:** Where, and by how much, does LB encoding beat a plain `(x,y,z)` PINN?

**Setup:** For **every** geometry above, run a matched **standard PINN** (identical network size, data, loss weights, training budget; input = raw coordinates, operators via autodiff). Same seeds/protocol.

**Measure:** side-by-side `E_u`, `E_τ`, convergence curves, wall-clock. Expected pattern (the hypothesis): parity on the straight tube (simple geometry, Euclidean ≈ geodesic), **growing Δ-PINN advantage** on the bend and stenosis where geodesic ≠ Euclidean, mirroring the >2-orders-of-magnitude gap the paper saw on the coil.

**Pass / go criterion:** none (this *is* the scientific result). The deliverable is a clear statement of the regime where geometric encoding pays off for volumetric Stokes — the core contribution of the study.

---

<a name="step-4"></a>
## Step 4 — What you must implement (2D-surface → 3D-volume)

The existing repo does triangular-surface FEM + scalar PDE in JAX. Four things must change/be added. You can stay in **JAX** to reuse the repo, or port to **PyTorch** (you know it and have an RTX 3080); both work. The FEM assembly is easiest with **FEniCSx (dolfinx)**, which gives you `A`, `M`, and gradient operators on tets essentially for free.

### 4.1 Assemble LB stiffness & mass matrices on tetrahedra

Two routes:

**(a) FEniCSx (recommended — least code, handles P2 tets directly):**

```python
import dolfinx, ufl
from dolfinx.fem import functionspace, form, petsc
from mpi4py import MPI

domain = dolfinx.io.gmshio.read_from_msh("tube.msh", MPI.COMM_WORLD, gdim=3)[0]
V = functionspace(domain, ("Lagrange", 2))          # P2 to match Giesbrecht 2nd-order tets
u, v = ufl.TrialFunction(V), ufl.TestFunction(V)

a_form = ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx   # stiffness  A_ij = ∫ ∇Ni·∇Nj
m_form = ufl.inner(u, v) * ufl.dx                        # mass       M_ij = ∫ Ni Nj

A = petsc.assemble_matrix(form(a_form)); A.assemble()   # natural (Neumann) BC → no BC applied
M = petsc.assemble_matrix(form(m_form)); M.assemble()
# convert PETSc → scipy.sparse.csr for the eigensolve (via A.getValuesCSR())
```

**(b) Hand-rolled scipy.sparse (full control, good for a from-scratch understanding):** for each tetrahedron compute the constant P1 gradient from the shape-function coefficients (`b`), element stiffness `Kₑ = Vₑ · Bᵀ B` and element mass `Mₑ = (Vₑ/20)·(1+δᵢⱼ)`, then scatter into global `scipy.sparse.lil_matrix`/`coo_matrix`. This mirrors what `Mesh.py` does for triangles; you are swapping triangle shape functions for tetra ones (4 nodes, volume `Vₑ = |det[...] |/6`). Use P2 only if you need the extra accuracy — start with P1 to get running.

### 4.2 Solve the generalized eigenproblem at scale

```python
from scipy.sparse.linalg import eigsh
# smallest K eigenvalues of A v = λ M v ; shift-invert around 0 because A is only PSD
vals, vecs = eigsh(A, k=K, M=M, sigma=1e-8, which='LM')   # 'LM' of (A-σM)⁻¹M ⇒ smallest λ
# vecs[:, k] are nodal eigenfunction values; M-orthonormal. Drop the first (λ≈0, constant) mode.
```

- For ≥100k second-order tets, `A`/`M` are large but very sparse; `eigsh` with shift-invert (ARPACK) and a sparse factorization of `(A − σM)` is the standard tool. If ARPACK struggles, use **SLEPc** (pairs with FEniCSx/PETSc) or **`lobpcg`** with an AMG preconditioner. This is a **one-time offline** cost.
- Save eigenpairs to disk (`.npz`); you'll reuse them across every training run.
- Build an **interpolation operator** that maps nodal eigenvectors to arbitrary query points (FEniCSx `Function.eval`, or barycentric interpolation via the containing tet) so collocation/data points get their `Φ(x)`.

### 4.3 Extend the physics loss from scalar to the Stokes vector system

The network now outputs **four fields**: `(u, v, w, p) = MLP_θ(Φ(x))`. Steady incompressible Stokes:

```
momentum:      μ ∇²u − ∇p = 0        (three component equations)
continuity:    ∇·u = 0
```

Reuse the FEM operators from §4.1 as the differential operators on the *nodal network outputs* (the paper's hybrid FEM–NN idea, now vectorized):

```python
# û_nodal: (n_nodes, 4) = MLP(Phi_nodes)   — evaluate network at every mesh node
U = u_nodal[:, 0:3]           # velocity components
P = u_nodal[:, 3]             # pressure

# FEM operators (precomputed sparse): Gx,Gy,Gz map nodal field -> nodal gradient component
#                                     L  = M^{-1} A  is the weak (nodal) Laplacian
lap_U   = -Minv @ (A @ U)                       # (n_nodes,3)  ≈ ∇²u per component
grad_P  = jnp.stack([Gx@P, Gy@P, Gz@P], -1)     # (n_nodes,3)  ≈ ∇p
div_U   = Gx@U[:,0] + Gy@U[:,1] + Gz@U[:,2]     # (n_nodes,)   ≈ ∇·u

r_mom = mu*lap_U - grad_P                        # momentum residual (vector)
r_con = div_U                                    # continuity residual (scalar)

L_pde = jnp.mean(r_mom**2) + w_div*jnp.mean(r_con**2)
L_bc  = jnp.mean((U[wall_nodes])**2)            # no-slip: u=0 on wall (soft)
L_data= jnp.mean((U[data_nodes] - u_obs)**2)    # sparse RBC velocity data
L = w_data*L_data + w_pde*L_pde + w_bc*L_bc
```

Practical notes:
- **Pressure gauge:** Stokes pressure is defined up to a constant; pin `p` at one node or subtract the mean before comparing to reference.
- **inf-sup / velocity–pressure coupling:** the classic FEM headache. Two mitigations — (i) use the same P2-velocity / P1-pressure (Taylor–Hood) *style* separation, or (ii) add a small **pressure-stabilization / grad-div** term. Simplest robust start: use **equal-order fields with a light stabilization** term on the continuity residual. Watch for checkerboard pressure modes; they signal you need stabilization.
- **Consider the velocity–vorticity or stream-function-free formulations** only if the primitive `(u,p)` form is unstable; start primitive.

### 4.4 Autodiff strategy

You have two consistent options — **do not mix them within one residual**:

1. **FEM operators for space (paper-consistent, recommended):** as above. Autodiff (JAX `grad`/PyTorch `autograd`) is used **only** to differentiate the scalar loss w.r.t. network weights `θ` for the optimizer — never w.r.t. `x`. This sidesteps the "no closed-form `Φ(x)`" problem entirely and reuses your FEM machinery.
2. **Autodiff-through-encoding (alternative):** fit a smooth differentiable surrogate `Φ̃(x)` (e.g. spectral interpolation) so you *can* autodiff the network w.r.t. `x`. More faithful to "pure PINN," but adds a differentiable-interpolation layer and its own error. Treat as a fallback/ablation, not the main path.

### 4.5 Extract WSS from the trained volumetric network

WSS is the tangential viscous traction at the wall:

```
τ_w = | (I − n⊗n) · (σ · n) |,   σ = μ(∇u + ∇uᵀ)   (pressure drops out of the tangential part)
```

Procedure:
1. From the trained network, get nodal velocity; apply the FEM gradient operator to get the **velocity-gradient tensor** `∇u` at wall nodes.
2. Compute the strain-rate / stress tensor `σ = μ(∇u + ∇uᵀ)`.
3. Get the **outward wall normal** `n` per wall face (from mesh face geometry).
4. Traction `t = σ·n`; remove the normal part: `t_tangential = t − (t·n)n`; **`τ_w = |t_tangential|`**.
5. For the straight tube this must equal `ΔP R/2L` and be circumferentially constant — your unit test.

Because WSS is a *near-wall gradient*, its accuracy is dominated by **near-wall mesh resolution** and by how well the encoding resolves the boundary layer — which is precisely what Experiments B and C interrogate. Consider a **boundary-layer-refined mesh** (thin wall elements) for the final WSS runs.

---

<a name="step-5"></a>
## Step 5 — Concrete 8-week plan with go/no-go gates

**Resources assumed:** personal laptop w/ RTX 3080 (or Colab Pro), Python + PyTorch (or JAX to reuse repo), FEniCSx/dolfinx, gmsh/pygmsh, scipy. **Reproducibility from day one:** fixed seeds, config files per run, log every metric; you will need this when the results become a thesis chapter.

| Week | Implement | Run | Measure | GO / NO-GO gate |
|---|---|---|---|---|
| **1** | Set up env (FEniCSx, JAX/PyTorch). Reproduce the repo's 2D coil/heat notebook end-to-end so you *know* the baseline works. Read `Mesh.py` line-by-line. | Original 2D examples. | Match paper's qualitative results (Δ-PINN beats PINN on coil). | **GO:** you can reproduce the 2D result. If not, resolve tooling before writing any new code. |
| **2** | 3D FEM assembly: tetra `A`, `M`, gradient ops (FEniCSx route + a hand-rolled P1 cross-check). Generalized eigensolve on a straight-tube mesh; visualize first ~10 volumetric LB eigenfunctions. | Eigensolve on tube (20–50k tets). | Eigenfunctions look smooth, respect the geometry; `λ` increasing; `M`-orthonormal to tolerance. | **GO:** eigenfunctions are sane and reproducible. (This alone answers "does LB generalize to 3D volumes?" — a publishable sub-result.) |
| **3** | Stokes vector loss (§4.3), no-slip BC, pressure gauge, WSS extractor (§4.5). Wire network(Φ) → nodal fields → FEM operators. | **Experiment A** forward (no data), straight tube. | `E_u`, `E_p`, `E_τ`; parabolic profile overlay; WSS vs `ΔP R/2L`. | **★ CRITICAL GATE:** `E_u<5%` **and** `E_τ<10%`. **If not met, stop and diagnose** (stabilization? mesh? weights?) before proceeding. This is the make-or-break of the whole thesis premise. |
| **4** | Inverse-problem harness: synthetic sparse "RBC" sampling, noise injection, data loss. | **Experiment A** inverse (sparse data). | WSS accuracy with sparse interior data. | **GO:** inverse recovers WSS within ~10–15%. |
| **5** | Sweep automation, multi-seed, near-wall error band metric. | **Experiment B** (`K` sweep) + **Experiment C** (cell-free-layer `δ` sweep). | `E_τ(K)`, near-wall `E_τ(K)`, `E_τ(δ)`; eigensolve timing. | **GO:** a reproducible `K*` with `E_τ<10%`; `E_τ(δ)` tolerable up to physiological cell-free thickness. A collapse in C is a *finding*, not a failure — document it. |
| **6** | Parametric bent-pipe + stenosis meshes; FEniCSx Taylor–Hood reference solver for truth. | **Experiment D** on bend + stenosis. | `E_u`, `E_τ` vs FEM; spatial WSS maps; peak-WSS error. | **GO:** `E_τ<15%` and peak-WSS error `<20%` on at least the bend. |
| **7** | Matched standard-PINN baseline (same net/data/budget, autodiff, raw coords). | **Experiment E** across all geometries. | Side-by-side `E_u`, `E_τ`, convergence, wall-clock. | **GO:** clear characterization of where LB encoding wins (expected: grows with curvature/geodesic mismatch). |
| **8** | Scale test on the **Giesbrecht chick-lumen mesh** (assemble LB matrices + eigensolve on ≥100k P2 tets; one qualitative WSS run). Write up. | Pipeline on real cardiac mesh; consolidate all results. | Does the pipeline run at scale? Is the WSS map plausible? Assemble figures + a short methods/results memo. | **Deliverable:** go/no-go recommendation for the thesis, with quantitative evidence. Optional stretch: Womersley unsteady case (§2.5). |

**Decision logic across the summer:**
- Weeks 1–3 answer the *existential* questions (does LB generalize to 3D volumes; does Stokes Δ-PINN recover analytical WSS). Passing Week 3 is the real green light.
- Weeks 4–5 answer the *feasibility* questions specific to your biology (sparse, wall-depleted RBC data).
- Weeks 6–7 answer the *value* question (complex geometry; does the encoding beat a plain PINN).
- Week 8 answers the *scalability* question and produces the thesis-proposal evidence.

**If a gate fails:** don't silently push on. A failed Week-3 gate means the primitive `(u,p)` Stokes formulation or the FEM-operator differentiation needs rethinking (stabilization, mesh refinement, or the autodiff-through-encoding alternative in §4.4) — budget a few days for that before declaring the method unsuitable. A failed Week-5C gate (WSS dies without near-wall data) is arguably the **most important scientific outcome** of the summer and reshapes the experimental design of the biology.

---

<a name="sources"></a>
## Sources

- Sahli Costabal, Pezzuto, Perdikaris, "Δ-PINNs: physics-informed neural networks on complex geometries," *Eng. Appl. Artif. Intell.* 127:107324 (2024). [arXiv HTML](https://arxiv.org/html/2209.03984v2) · [GitHub repo](https://github.com/fsahli/Delta-PINNs) · [OpenReview](https://openreview.net/forum?id=5P96KWeULzE)
- Related 3D-PINN follow-ons: [Fast parametric 3D PINN for fluid flows in complex geometries (ScienceDirect, 2026)](https://www.sciencedirect.com/science/article/pii/S2590123026016178) · [PINNs for Navier–Stokes in complex geometries (EAAI, 2025)](https://www.sciencedirect.com/science/article/pii/S0952197625003471)
- FDA benchmark nozzle: [Multilaboratory PIV analysis (PubMed)](https://pubmed.ncbi.nlm.nih.gov/21428676/) · [FDA nozzle CFD validation (PLOS ONE / PMC)](https://pmc.ncbi.nlm.nih.gov/articles/PMC5464577/) · data at `fdacfd.nci.nih.gov` and `nciphub.org/wiki/FDA_CFD`
- Embryonic-heart CFD context (collaborator line of work): [Anatomically informed CFD for hemodynamics in the developing heart (PLOS ONE, 2025)](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0322233)
