import argparse
from pathlib import Path

from _bootstrap import ROOT

import torch

from pinn_learn.models import MLP
from pinn_learn.plotting import plot_loss, plot_poisson_solution
from pinn_learn.problems import Poisson1D
from pinn_learn.training import TrainConfig, train_pinn


def parse_args():
    parser = argparse.ArgumentParser(description="Day 2: solve a 1D Poisson equation with a hand-written PINN.")
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "day2_poisson_1d")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(42)

    problem = Poisson1D(n_interior=128, n_boundary=2)
    model = MLP([1, 32, 32, 32, 1])
    history = train_pinn(problem, model, TrainConfig(epochs=args.epochs, learning_rate=1e-3, log_every=max(1, args.epochs // 5)))

    loss_path = plot_loss(history, args.output_dir / "loss.png")
    solution_path = plot_poisson_solution(problem, model, args.output_dir / "solution.png")
    print(f"wrote {loss_path}")
    print(f"wrote {solution_path}")


if __name__ == "__main__":
    main()
