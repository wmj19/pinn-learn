import math

import torch

from pinn_learn.problems import Heat1D, InverseHeat1D, Poisson1D


def test_poisson_exact_solution_satisfies_residual_and_boundaries():
    problem = Poisson1D(n_interior=8, n_boundary=2)
    x = torch.linspace(0.0, 1.0, 8).reshape(-1, 1).requires_grad_(True)
    u = problem.exact_solution(x)

    residual = problem.residual(x, u)
    boundary_x, boundary_u = problem.boundary_points()

    torch.testing.assert_close(residual, torch.zeros_like(residual), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(problem.exact_solution(boundary_x), boundary_u)


def test_heat_exact_solution_satisfies_residual_initial_and_boundaries():
    alpha = 0.2
    problem = Heat1D(alpha=alpha, n_interior=8, n_boundary=4, n_initial=4)
    xt = torch.tensor(
        [[0.2, 0.0], [0.4, 0.1], [0.6, 0.2], [0.8, 0.3]],
        requires_grad=True,
    )
    u = problem.exact_solution(xt)

    residual = problem.residual(xt, u)
    initial_xt, initial_u = problem.initial_points()
    boundary_xt, boundary_u = problem.boundary_points()

    torch.testing.assert_close(residual, torch.zeros_like(residual), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(problem.exact_solution(initial_xt), initial_u)
    torch.testing.assert_close(problem.exact_solution(boundary_xt), boundary_u)


def test_inverse_heat_has_trainable_alpha_parameter():
    problem = InverseHeat1D(true_alpha=0.2, initial_alpha=0.1)

    params = list(problem.parameters())

    assert len(params) == 1
    assert params[0].requires_grad
    assert math.isclose(float(problem.alpha.detach()), 0.1, rel_tol=0.0, abs_tol=1e-6)
