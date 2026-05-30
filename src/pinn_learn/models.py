from collections.abc import Callable

import torch
from torch import nn


def _activation(name: str) -> Callable[[], nn.Module]:
    activations: dict[str, Callable[[], nn.Module]] = {
        "tanh": nn.Tanh,
        "relu": nn.ReLU,
        "silu": nn.SiLU,
    }
    if name not in activations:
        raise ValueError(f"Unknown activation {name!r}; choose one of {sorted(activations)}")
    return activations[name]


class MLP(nn.Module):
    """Fully connected network used as the PINN solution approximator."""

    def __init__(self, layers: list[int], activation: str = "tanh"):
        super().__init__()
        if len(layers) < 2:
            raise ValueError("layers must include at least input and output sizes")

        activation_factory = _activation(activation)
        modules: list[nn.Module] = []
        for in_features, out_features in zip(layers[:-2], layers[1:-1], strict=True):
            modules.append(nn.Linear(in_features, out_features))
            modules.append(activation_factory())
        modules.append(nn.Linear(layers[-2], layers[-1]))
        self.net = nn.Sequential(*modules)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
