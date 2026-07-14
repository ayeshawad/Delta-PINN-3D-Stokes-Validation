"""
Reference solutions the Δ-PINN is validated against.

- Straight tube: ANALYTIC (Poiseuille) — exact velocity and WSS.
- Bent pipe / stenosis / FDA nozzle: no closed form. Use a high-fidelity FEM
  reference (FEniCSx Taylor–Hood P2/P1) computed on a fine mesh. That solver is
  provided here but requires dolfinx (runs on your laptop/Colab, not in CI).

The straight-tube analytic reference has zero dependencies and is used by the
Week-3 gate; the FEniCSx path is used for Experiments D (bend, stenosis, FDA).
"""
from __future__ import annotations
import numpy as np
from . import wss


# ----------------------------------------------------------------------------
# Analytic: straight-tube Poiseuille
# ----------------------------------------------------------------------------
def poiseuille_reference(nodes, radius, mu, G, axis=2):
    """Exact Poiseuille velocity field (n_nodes,3) and scalar wall WSS = G*R/2.

    axis: flow direction (2 = +z). Radial coordinate is the in-plane distance.
    """
    perp = [i for i in range(3) if i != axis]
    r = np.linalg.norm(nodes[:, perp], axis=1)
    u = np.zeros((len(nodes), 3))
    u[:, axis] = wss.poiseuille_velocity(r, radius, mu, G)
    return u, wss.poiseuille_wss(radius, G)


# ----------------------------------------------------------------------------
# High-fidelity FEM reference (FEniCSx Taylor–Hood) — requires dolfinx
# ----------------------------------------------------------------------------
def fenicsx_stokes_reference(mesh_file, mu, inlet_marker, outlet_marker,
                             wall_marker, delta_p, gdim=3):
    """Solve steady Stokes with Taylor–Hood P2/P1 on a fine mesh for a truth field.

    Returns (velocity_P2, pressure_P1) as dolfinx Functions plus a callable to
    sample velocity at arbitrary points (for comparison on the coarse Δ-PINN mesh).
    Raises ImportError with guidance if dolfinx is unavailable.

    NOTE: run this ONCE on a fine mesh to generate the reference, save the sampled
    velocity to .npz, then compare the Δ-PINN (trained on the coarse mesh) against it.
    """
    try:
        import dolfinx
        from dolfinx import fem, io
        from dolfinx.fem.petsc import LinearProblem
        import ufl
        from mpi4py import MPI
        from basix.ufl import element, mixed_element
    except ImportError as e:  # pragma: no cover
        raise ImportError(
            "fenicsx_stokes_reference needs FEniCSx (dolfinx). Install via conda "
            "(environment.yml) locally, or the fem-on-colab bootstrap on Colab. "
            "This function is meant to run on your machine, not in CI."
        ) from e

    domain, _, facet_tags = io.gmshio.read_from_msh(mesh_file, MPI.COMM_WORLD, gdim=gdim)
    P2 = element("Lagrange", domain.basix_cell(), 2, shape=(gdim,))
    P1 = element("Lagrange", domain.basix_cell(), 1)
    W = fem.functionspace(domain, mixed_element([P2, P1]))

    (u, p) = ufl.TrialFunctions(W)
    (v, q) = ufl.TestFunctions(W)
    a = (mu * ufl.inner(ufl.grad(u), ufl.grad(v)) - p * ufl.div(v)
         - q * ufl.div(u)) * ufl.dx
    # pressure-drop drives the flow via boundary traction; no-slip on walls
    n = ufl.FacetNormal(domain)
    ds = ufl.Measure("ds", domain=domain, subdomain_data=facet_tags)
    L = (- delta_p * ufl.inner(n, v) * ds(inlet_marker)
         + 0.0 * ufl.inner(n, v) * ds(outlet_marker))

    # no-slip Dirichlet BC on walls (velocity subspace)
    W0 = W.sub(0)
    Vsub, _ = W0.collapse()
    wall_dofs = fem.locate_dofs_topological(
        (W0, Vsub), domain.topology.dim - 1,
        facet_tags.find(wall_marker))
    zero = fem.Function(Vsub); zero.x.array[:] = 0.0
    bc = fem.dirichletbc(zero, wall_dofs, W0)

    problem = LinearProblem(a, L, bcs=[bc],
                            petsc_options={"ksp_type": "preonly", "pc_type": "lu"})
    wh = problem.solve()
    uh = wh.sub(0).collapse()
    ph = wh.sub(1).collapse()

    def sample_velocity(points):
        """Evaluate uh at (m,3) points; returns (m,3). Uses dolfinx geometry query."""
        from dolfinx.geometry import (bb_tree, compute_collisions_points,
                                       compute_colliding_cells)
        pts = np.asarray(points, dtype=np.float64)
        tree = bb_tree(domain, domain.topology.dim)
        cand = compute_collisions_points(tree, pts)
        cells = compute_colliding_cells(domain, cand, pts)
        first = [cells.links(i)[0] if len(cells.links(i)) else 0 for i in range(len(pts))]
        return uh.eval(pts, np.array(first, dtype=np.int32))

    return uh, ph, sample_velocity
