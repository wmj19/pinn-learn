from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class TrainConfig:
    epochs: int = 1000
    learning_rate: float = 1e-3
    log_every: int = 100
    loss_weights: dict[str, float] | None = None


def train_pinn(problem, model: nn.Module, config: TrainConfig) -> dict[str, list[float]]:
    """Train a PINN and return a per-epoch loss history."""
    extra_params = list(problem.parameters()) if hasattr(problem, "parameters") else []
    optimizer = torch.optim.Adam(
        list(model.parameters()) + extra_params,
        lr=config.learning_rate,
    )
    history: dict[str, list[float]] = {"total_loss": []}
    weights = config.loss_weights or {}

    for epoch in range(1, config.epochs + 1):
        optimizer.zero_grad()
        terms = problem.loss_terms(model)
        total_loss = sum(weights.get(name, 1.0) * loss for name, loss in terms.items())
        total_loss.backward()
        optimizer.step()

        history["total_loss"].append(float(total_loss.detach()))
        for name, loss in terms.items():
            history.setdefault(name, []).append(float(loss.detach()))

        if config.log_every > 0 and (epoch == 1 or epoch % config.log_every == 0):
            print(f"epoch={epoch:05d} total_loss={float(total_loss.detach()):.6e}")

    return history
