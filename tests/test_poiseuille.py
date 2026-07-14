"""Analytical Poiseuille references + WSS extraction sanity."""
import numpy as np
from deltapinn3d import wss, fem, geometry


def test_poiseuille_wss_formula():
    R, G = 1.5, 4.0
    assert np.isclose(wss.poiseuille_wss(R, G), G * R / 2.0)


def test_poiseuille_profile_zero_at_wall_max_at_center():
    R, mu, G = 1.0, 0.5, 2.0
    assert np.isclose(wss.poiseuille_velocity(R, R, mu, G), 0.0)      # no-slip
    umax = wss.poiseuille_velocity(0.0, R, mu, G)
    assert np.isclose(umax, G * R**2 / (4 * mu))                      # centerline max


def test_wss_extraction_on_analytic_poiseuille_field():
    """Feed the EXACT parabolic field on a tube mesh; extracted WSS must match G R/2."""
    R, mu, G, Lz = 1.0, 1.0, 2.0, 4.0
    nodes, tets, wall = geometry.cylinder_mesh(R, Lz, n_r=6, n_theta=16, n_z=8)
    Gx, Gy, Gz = fem.gradient_operators(nodes, tets)
    r = np.linalg.norm(nodes[:, :2], axis=1)
    vel = np.zeros((len(nodes), 3))
    vel[:, 2] = wss.poiseuille_velocity(r, R, mu, G)   # exact u_z(r)
    wall_idx = np.where(wall)[0]
    normals = nodes[wall_idx].copy(); normals[:, 2] = 0.0
    tau = wss.extract_wss(vel, Gx, Gy, Gz, wall_idx, normals, mu)
    # coarse mesh + nodal-averaged gradient -> allow generous tolerance; sign/scale check
    assert np.median(tau) > 0
    assert 0.4 * (G * R / 2) < np.median(tau) < 1.8 * (G * R / 2)
