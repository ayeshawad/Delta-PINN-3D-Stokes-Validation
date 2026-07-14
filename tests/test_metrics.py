"""Metric correctness (numpy only)."""
import numpy as np
from deltapinn3d import metrics, geometry, fem


def test_rel_l2_zero_for_identical():
    x = np.random.default_rng(0).standard_normal((50, 3))
    assert metrics.rel_l2(x, x) < 1e-12


def test_pressure_error_invariant_to_constant():
    rng = np.random.default_rng(1)
    p_ref = rng.standard_normal(40)
    p_pred = p_ref + 7.3           # pure gauge shift
    assert metrics.pressure_error(p_pred, p_ref) < 1e-10


def test_divergence_of_constant_field_is_zero():
    nodes, tets = geometry.unit_box_mesh(5)
    Gx, Gy, Gz = fem.gradient_operators(nodes, tets)
    u = np.tile([1.0, -2.0, 0.5], (len(nodes), 1))   # constant -> divergence 0
    assert metrics.divergence_norm(u, Gx, Gy, Gz) < 1e-8


def test_wss_error_scalar_ref():
    tau = np.full(10, 1.0)
    assert metrics.wss_error(tau, 1.0) < 1e-12
    assert abs(metrics.wss_error(np.full(10, 1.1), 1.0) - 0.1) < 1e-9
