"""
Lightweight tetrahedral mesh generators for tests and Experiment A.

- unit_box_mesh(n): structured [0,1]^3 split into tets. The Neumann Laplacian
  spectrum of a box is ANALYTIC (λ = π²(i²+j²+k²)), so this is our ground-truth
  check that the 3D LB eigen-machinery is correct.
- cylinder_mesh(...): a coarse tube for the Poiseuille proof-of-concept. For
  production meshes use gmsh/pygmsh (see notebooks) — this is a dependency-free
  starter so tests run in any environment.
"""
from __future__ import annotations
import numpy as np


def unit_box_mesh(n: int = 8, L: float = 1.0):
    """Structured mesh of [0,L]^3 with n subdivisions/axis; each cube -> 6 tets."""
    xs = np.linspace(0.0, L, n + 1)
    grid = np.array(np.meshgrid(xs, xs, xs, indexing="ij"))  # (3, n+1, n+1, n+1)
    nodes = grid.reshape(3, -1).T.copy()

    def nid(i, j, k):
        return (i * (n + 1) + j) * (n + 1) + k

    # 6-tet (Kuhn) decomposition of each unit cube
    perms = [(0, 1, 3, 7), (0, 3, 2, 7), (0, 2, 6, 7),
             (0, 6, 4, 7), (0, 4, 5, 7), (0, 5, 1, 7)]
    corner = [(0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1),
              (1, 0, 0), (1, 0, 1), (1, 1, 0), (1, 1, 1)]
    tets = []
    for i in range(n):
        for j in range(n):
            for k in range(n):
                c = [nid(i + dx, j + dy, k + dz) for dx, dy, dz in corner]
                for a, b, cc, d in perms:
                    tets.append([c[a], c[b], c[cc], c[d]])
    return nodes, np.array(tets, dtype=int)


def cylinder_mesh(radius: float = 1.0, length: float = 5.0,
                  n_r: int = 6, n_theta: int = 12, n_z: int = 20):
    """Coarse tetrahedral mesh of a circular cylinder aligned with +z.

    Returns (nodes, tets, wall_mask) where wall_mask marks nodes on r≈radius.
    A structured cylindrical grid split into tets. Good enough for a first
    Poiseuille run; swap for a gmsh mesh once the pipeline works.
    """
    rs = np.linspace(0.0, radius, n_r + 1)
    ths = np.linspace(0.0, 2 * np.pi, n_theta, endpoint=False)
    zs = np.linspace(0.0, length, n_z + 1)

    nodes = []
    index = {}
    for iz, z in enumerate(zs):
        for ir, r in enumerate(rs):
            if ir == 0:
                key = (iz, 0, 0)
                if key not in index:
                    index[key] = len(nodes); nodes.append((0.0, 0.0, z))
                for it in range(n_theta):
                    index[(iz, 0, it)] = index[key]
            else:
                for it, th in enumerate(ths):
                    index[(iz, ir, it)] = len(nodes)
                    nodes.append((r * np.cos(th), r * np.sin(th), z))
    nodes = np.array(nodes)

    def hexes():
        for iz in range(n_z):
            for ir in range(n_r):
                for it in range(n_theta):
                    it2 = (it + 1) % n_theta
                    yield [index[(iz, ir, it)],   index[(iz, ir, it2)],
                           index[(iz, ir + 1, it2)], index[(iz, ir + 1, it)],
                           index[(iz + 1, ir, it)], index[(iz + 1, ir, it2)],
                           index[(iz + 1, ir + 1, it2)], index[(iz + 1, ir + 1, it)]]

    perms = [(0, 1, 3, 7), (0, 3, 2, 7), (0, 2, 6, 7),
             (0, 6, 4, 7), (0, 4, 5, 7), (0, 5, 1, 7)]
    tets = []
    for h in hexes():
        for a, b, c, d in perms:
            t = [h[a], h[b], h[c], h[d]]
            if len({*t}) == 4:
                tets.append(t)
    tets = np.array(tets, dtype=int)

    r_node = np.linalg.norm(nodes[:, :2], axis=1)
    wall_mask = r_node > radius - 1e-9
    return nodes, tets, wall_mask
