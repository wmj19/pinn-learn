"""Small PyTorch building blocks for learning Physics-Informed Neural Networks."""

from pinn_learn.autodiff import grad, second_grad
from pinn_learn.models import MLP
from pinn_learn.problems import Heat1D, InverseHeat1D, Poisson1D
from pinn_learn.training import TrainConfig, train_pinn

__all__ = [
    "Heat1D",
    "InverseHeat1D",
    "MLP",
    "Poisson1D",
    "TrainConfig",
    "grad",
    "second_grad",
    "train_pinn",
]
