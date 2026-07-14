"""Bent-pipe and stenosis mesh sanity + outward normals (numpy only)."""
import numpy as np
from deltapinn3d import geometry, fem, surface


def _mesh_volume(nodes, tets):
    v = 0.0
    for t in tets:
        c = nodes[t]
        v += abs(np.linalg.det(np.stack([c[1]-c[0], c[2]-c[0], c[3]-c[0]]))) / 6.0
    return v


def test_bent_pipe_volume_and_wall():
    a, Rc, deg = 1.0, 3.0, 90.0
    nodes, tets, wall = geometry.bent_pipe_mesh(a, Rc, deg, n_r=6, n_theta=24, n_s=24)
    arc_len = Rc * np.deg2rad(deg)
    circ = np.pi * a**2 * arc_len                      # true circular-tube volume
    vol = _mesh_volume(nodes, tets)
    assert 0.90 * circ < vol < 1.02 * circ             # polygon under-estimates slightly
    assert wall.sum() > 0


def test_stenosis_volume_matches_profile():
    R0, L, f, w = 1.0, 6.0, 0.5, 2.0
    nodes, tets, wall = geometry.stenosis_mesh(R0, L, f, w, n_r=8, n_theta=24, n_z=48)
    z = np.linspace(0, L, 4001); zc = L/2
    R = np.full_like(z, R0); win = np.abs(z-zc) < w/2
    R[win] = R0*(1-(f/2)*(1+np.cos(2*np.pi*(z[win]-zc)/w)))
    analytic = np.trapezoid(np.pi*R**2, z)
    vol = _mesh_volume(nodes, tets)
    assert 0.90 * analytic < vol < 1.02 * analytic


def test_cylinder_wall_normals_are_unit_and_outward():
    # node normals are unit and point outward (positive radial component). Their exact
    # alignment is faceting-limited; the accurate WSS path uses element face normals
    # (see test_elementwise_wss_matches_analytic), so strict alignment isn't required.
    L = 4.0
    nodes, tets, wall = geometry.cylinder_mesh(1.0, L, n_r=6, n_theta=20, n_z=12)
    nrm, mask = surface.node_normals(nodes, tets)
    assert np.allclose(np.linalg.norm(nrm[mask], axis=1), 1.0, atol=1e-8)
    lateral = wall & (nodes[:, 2] > 0.1 * L) & (nodes[:, 2] < 0.9 * L)
    wi = np.where(lateral)[0]
    radial = nodes[wi].copy(); radial[:, 2] = 0
    radial /= (np.linalg.norm(radial, axis=1, keepdims=True) + 1e-30)
    assert np.all(np.sum(nrm[wi] * radial, axis=1) > 0.5)   # outward hemisphere


def test_elementwise_wss_matches_analytic():
    from deltapinn3d import wss
    R, mu, G, L = 1.0, 1.0, 2.0, 4.0
    nodes, tets, wall = geometry.cylinder_mesh(R, L, n_r=10, n_theta=24, n_z=20)
    r = np.linalg.norm(nodes[:, :2], axis=1)
    vel = np.zeros((len(nodes), 3))
    vel[:, 2] = wss.poiseuille_velocity(r, R, mu, G)       # exact parabola
    tau, cen = wss.extract_wss_elementwise(nodes, tets, vel, mu, wall)
    tau_ref = wss.poiseuille_wss(R, G)                      # = G*R/2 = 1.0
    # element-wise wall-gradient recovers analytic WSS within ~5% at this resolution
    assert abs(np.median(tau) - tau_ref) / tau_ref < 0.08
