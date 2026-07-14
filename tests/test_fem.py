"""FEM assembly correctness — runnable with numpy/scipy only."""
import numpy as np
from deltapinn3d import fem, geometry


def test_stiffness_symmetric_and_constant_in_kernel():
    nodes, tets = geometry.unit_box_mesh(4)
    A, M = fem.assemble(nodes, tets)
    # symmetry
    assert abs((A - A.T)).max() < 1e-10
    # constant field is in the kernel of the stiffness matrix: A @ 1 ≈ 0
    ones = np.ones(len(nodes))
    assert np.abs(A @ ones).max() < 1e-9


def test_mass_matrix_integrates_to_volume():
    nodes, tets = geometry.unit_box_mesh(5, L=1.0)
    A, M = fem.assemble(nodes, tets)
    # sum of all mass entries = ∫ 1 dΩ = volume of unit cube = 1
    total = M.sum()
    assert abs(total - 1.0) < 1e-8


def test_gradient_operator_reproduces_linear_field():
    nodes, tets = geometry.unit_box_mesh(5)
    Gx, Gy, Gz = fem.gradient_operators(nodes, tets)
    f = 3.0 * nodes[:, 0] - 2.0 * nodes[:, 1] + nodes[:, 2]  # linear field
    # gradient of a linear field is exact and constant
    assert np.allclose(Gx @ f, 3.0, atol=1e-8)
    assert np.allclose(Gy @ f, -2.0, atol=1e-8)
    assert np.allclose(Gz @ f, 1.0, atol=1e-8)
