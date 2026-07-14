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


def _swept_tube(centers, e1s, e2s, radii, n_r=6, n_theta=16):
    """General circular-cross-section tube swept along a centerline.

    centers,e1s,e2s: (n_s+1, 3) centerline points and orthonormal cross-section frame.
    radii: (n_s+1,) radius at each station. Returns (nodes, tets, wall_mask).
    Used to build straight, bent (Dean), and stenosed tubes with one code path.
    """
    n_s = len(centers) - 1
    ths = np.linspace(0.0, 2 * np.pi, n_theta, endpoint=False)
    nodes, index = [], {}
    for isx in range(n_s + 1):
        c, e1, e2, R = centers[isx], e1s[isx], e2s[isx], radii[isx]
        # center node (ir=0), shared across all angular indices
        cid = len(nodes); nodes.append(tuple(c))
        for it in range(n_theta):
            index[(isx, 0, it)] = cid
        for ir in range(1, n_r + 1):
            rr = R * ir / n_r
            for it, th in enumerate(ths):
                index[(isx, ir, it)] = len(nodes)
                nodes.append(tuple(c + rr * (np.cos(th) * e1 + np.sin(th) * e2)))
    nodes = np.array(nodes)

    perms = [(0, 1, 3, 7), (0, 3, 2, 7), (0, 2, 6, 7),
             (0, 6, 4, 7), (0, 4, 5, 7), (0, 5, 1, 7)]
    tets = []
    for isx in range(n_s):
        for ir in range(n_r):
            for it in range(n_theta):
                it2 = (it + 1) % n_theta
                h = [index[(isx, ir, it)],   index[(isx, ir, it2)],
                     index[(isx, ir + 1, it2)], index[(isx, ir + 1, it)],
                     index[(isx + 1, ir, it)],   index[(isx + 1, ir, it2)],
                     index[(isx + 1, ir + 1, it2)], index[(isx + 1, ir + 1, it)]]
                for a, b, cc, d in perms:
                    t = [h[a], h[b], h[cc], h[d]]
                    if len(set(t)) == 4:
                        tets.append(t)
    tets = np.array(tets, dtype=int)

    wall = np.zeros(len(nodes), dtype=bool)
    for isx in range(n_s + 1):
        for it in range(n_theta):
            wall[index[(isx, n_r, it)]] = True
    return nodes, tets, wall


def bent_pipe_mesh(a=1.0, Rc=3.0, bend_deg=90.0, n_r=6, n_theta=16, n_s=24):
    """Circular pipe (radius a) whose centerline is an arc of radius Rc — Dean-flow test.

    Curvature makes geodesic ≠ Euclidean distance in a *volume*: the 3D analogue of
    the coil that motivated Δ-PINNs. Returns (nodes, tets, wall_mask).
    """
    s = np.linspace(0.0, np.deg2rad(bend_deg), n_s + 1)
    centers = np.stack([Rc * np.sin(s), np.zeros_like(s), Rc * (1 - np.cos(s))], axis=1)
    e1 = np.stack([-np.sin(s), np.zeros_like(s), np.cos(s)], axis=1)   # in-plane normal
    e2 = np.tile(np.array([0.0, 1.0, 0.0]), (n_s + 1, 1))              # binormal
    radii = np.full(n_s + 1, a)
    return _swept_tube(centers, e1, e2, radii, n_r, n_theta)


def stenosis_mesh(R0=1.0, length=6.0, throat_frac=0.5, throat_width=2.0,
                  n_r=6, n_theta=16, n_z=40):
    """Straight tube with a smooth cosine constriction — peak-WSS / hotspot test.

    throat_frac = fractional radius reduction at the throat (0.5 -> 50% radius).
    Returns (nodes, tets, wall_mask).
    """
    z = np.linspace(0.0, length, n_z + 1)
    zc = length / 2.0
    radii = np.full_like(z, R0)
    in_win = np.abs(z - zc) < throat_width / 2.0
    radii[in_win] = R0 * (1 - (throat_frac / 2.0) *
                          (1 + np.cos(2 * np.pi * (z[in_win] - zc) / throat_width)))
    centers = np.stack([np.zeros_like(z), np.zeros_like(z), z], axis=1)
    e1 = np.tile(np.array([1.0, 0.0, 0.0]), (n_z + 1, 1))
    e2 = np.tile(np.array([0.0, 1.0, 0.0]), (n_z + 1, 1))
    return _swept_tube(centers, e1, e2, radii, n_r, n_theta)
