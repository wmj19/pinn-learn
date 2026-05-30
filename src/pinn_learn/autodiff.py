import torch


def grad(y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Return dy/dx for batched scalar outputs."""
    (dy_dx,) = torch.autograd.grad(
        outputs=y,
        inputs=x,
        grad_outputs=torch.ones_like(y),
        create_graph=True,
        retain_graph=True,
    )
    return dy_dx


def second_grad(y: torch.Tensor, x: torch.Tensor, component: int = 0) -> torch.Tensor:
    """Return the second derivative with respect to one input component."""
    dy_dx = grad(y, x)[:, component : component + 1]
    d2y_dx2 = grad(dy_dx, x)[:, component : component + 1]
    return d2y_dx2
