from pathlib import Path

import torch

from pinn_learn.models import MLP
from pinn_learn.plotting import plot_loss, plot_poisson_solution
from pinn_learn.problems import Poisson1D
from pinn_learn.training import TrainConfig, train_pinn


def test_train_pinn_returns_finite_history_for_short_poisson_run():
    torch.manual_seed(7)
    problem = Poisson1D(n_interior=12, n_boundary=2)
    model = MLP([1, 8, 8, 1])
    config = TrainConfig(epochs=3, learning_rate=1e-3, log_every=1)

    history = train_pinn(problem, model, config)

    assert history["total_loss"][0] > 0.0
    assert len(history["total_loss"]) == 3
    assert all(torch.isfinite(torch.tensor(value)) for value in history["total_loss"])


def test_plot_helpers_create_png_files(tmp_path: Path):
    problem = Poisson1D(n_interior=8, n_boundary=2)
    model = MLP([1, 8, 1])
    history = {"total_loss": [2.0, 1.0], "residual_loss": [1.5, 0.8], "boundary_loss": [0.5, 0.2]}

    loss_path = plot_loss(history, tmp_path / "loss.png")
    solution_path = plot_poisson_solution(problem, model, tmp_path / "solution.png", points=16)

    assert loss_path.exists()
    assert solution_path.exists()
    assert loss_path.stat().st_size > 0
    assert solution_path.stat().st_size > 0
