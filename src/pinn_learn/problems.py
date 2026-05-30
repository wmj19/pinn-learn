from dataclasses import dataclass
import math

import torch
from torch import nn

from pinn_learn.autodiff import grad, second_grad


@dataclass
class Poisson1D:
    """1D Poisson problem with exact solution u(x) = sin(pi x)."""

    n_interior: int = 128
    n_boundary: int = 2

    def sample_interior(self) -> torch.Tensor:
        return torch.rand(self.n_interior, 1, requires_grad=True)

    def boundary_points(self) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.tensor([[0.0], [1.0]])
        u = torch.zeros_like(x)
        return x, u

    def exact_solution(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sin(math.pi * x)

    def residual(self, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        return second_grad(u, x) + (math.pi**2) * torch.sin(math.pi * x)

    def loss_terms(self, model: nn.Module) -> dict[str, torch.Tensor]:
        x_interior = self.sample_interior()
        u_interior = model(x_interior)
        residual = self.residual(x_interior, u_interior)

        x_boundary, u_boundary = self.boundary_points()
        u_boundary_pred = model(x_boundary)

        return {
            "residual_loss": torch.mean(residual**2),
            "boundary_loss": torch.mean((u_boundary_pred - u_boundary) ** 2),
        }


@dataclass
class Heat1D:
    """1D heat equation u_t - alpha u_xx = 0 on x,t in [0, 1]."""

    alpha: float = 0.2
    n_interior: int = 256
    n_boundary: int = 64
    n_initial: int = 64

    def sample_interior(self) -> torch.Tensor:
        return torch.rand(self.n_interior, 2, requires_grad=True)

    def initial_points(self) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.linspace(0.0, 1.0, self.n_initial).reshape(-1, 1)
        t = torch.zeros_like(x)
        xt = torch.cat([x, t], dim=1)
        return xt, self.exact_solution(xt)

    def boundary_points(self) -> tuple[torch.Tensor, torch.Tensor]:
        count_per_side = max(1, self.n_boundary // 2)
        t = torch.linspace(0.0, 1.0, count_per_side).reshape(-1, 1)
        left = torch.cat([torch.zeros_like(t), t], dim=1)
        right = torch.cat([torch.ones_like(t), t], dim=1)
        xt = torch.cat([left, right], dim=0)
        return xt, torch.zeros(xt.shape[0], 1)

    def exact_solution(self, xt: torch.Tensor) -> torch.Tensor:
        x = xt[:, 0:1]
        t = xt[:, 1:2]
        return torch.sin(math.pi * x) * torch.exp(-self._alpha_for_exact() * (math.pi**2) * t)

    def residual(self, xt: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        du_dxt = grad(u, xt)
        u_t = du_dxt[:, 1:2]
        u_xx = second_grad(u, xt, component=0)
        return u_t - self._alpha_for_residual() * u_xx

    def loss_terms(self, model: nn.Module) -> dict[str, torch.Tensor]:
        xt_interior = self.sample_interior()
        u_interior = model(xt_interior)
        residual = self.residual(xt_interior, u_interior)

        xt_boundary, u_boundary = self.boundary_points()
        xt_initial, u_initial = self.initial_points()

        return {
            "residual_loss": torch.mean(residual**2),
            "boundary_loss": torch.mean((model(xt_boundary) - u_boundary) ** 2),
            "initial_loss": torch.mean((model(xt_initial) - u_initial) ** 2),
        }

    def parameters(self):
        return []

    def _alpha_for_exact(self) -> torch.Tensor | float:
        return self.alpha

    def _alpha_for_residual(self) -> torch.Tensor | float:
        return self.alpha


class InverseHeat1D(Heat1D):
    """Heat equation where alpha is learned from physics and sparse observations."""

    def __init__(
        self,
        true_alpha: float = 0.2,
        initial_alpha: float = 0.1,
        n_interior: int = 256,
        n_boundary: int = 64,
        n_initial: int = 64,
        n_observation: int = 32,
    ):
        super().__init__(
            alpha=true_alpha,
            n_interior=n_interior,
            n_boundary=n_boundary,
            n_initial=n_initial,
        )
        self.true_alpha = true_alpha
        self.alpha = nn.Parameter(torch.tensor(float(initial_alpha)))
        self.n_observation = n_observation

    def observation_points(self) -> tuple[torch.Tensor, torch.Tensor]:
        xt = torch.rand(self.n_observation, 2)
        with torch.no_grad():
            u = self.exact_solution(xt)
        return xt, u

    def loss_terms(self, model: nn.Module) -> dict[str, torch.Tensor]:
        terms = super().loss_terms(model)
        xt_obs, u_obs = self.observation_points()
        terms["data_loss"] = torch.mean((model(xt_obs) - u_obs) ** 2)
        return terms

    def parameters(self):
        return [self.alpha]

    def _alpha_for_exact(self) -> float:
        return self.true_alpha

    def _alpha_for_residual(self) -> torch.Tensor:
        return self.alpha
