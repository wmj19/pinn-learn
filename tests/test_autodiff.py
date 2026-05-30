import torch

from pinn_learn.autodiff import grad, second_grad


def test_grad_computes_first_derivative_for_cubic_function():
    x = torch.tensor([[1.0], [2.0], [3.0]], requires_grad=True)
    y = x**3

    dy_dx = grad(y, x)

    torch.testing.assert_close(dy_dx, 3.0 * x**2)


def test_second_grad_computes_second_derivative_for_cubic_function():
    x = torch.tensor([[1.0], [2.0], [3.0]], requires_grad=True)
    y = x**3

    d2y_dx2 = second_grad(y, x)

    torch.testing.assert_close(d2y_dx2, 6.0 * x)
