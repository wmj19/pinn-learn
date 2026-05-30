import argparse
from pathlib import Path

from _bootstrap import ROOT

import torch

from pinn_learn.models import MLP
from pinn_learn.plotting import plot_loss, plot_poisson_solution
from pinn_learn.problems import Poisson1D
from pinn_learn.training import TrainConfig, train_pinn


def parse_args():
    parser = argparse.ArgumentParser(description="Day 3: compare small Poisson PINN training settings.")
    parser.add_argument("--epochs", type=int, default=600)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "day3_compare_poisson")
    return parser.parse_args()


def run_case(name: str, n_interior: int, width: int, learning_rate: float, epochs: int, output_dir: Path) -> float:
    torch.manual_seed(42)
    problem = Poisson1D(n_interior=n_interior, n_boundary=2)
    model = MLP([1, width, width, 1])
    history = train_pinn(
        problem,
        model,
        TrainConfig(epochs=epochs, learning_rate=learning_rate, log_every=max(1, epochs // 3)),
    )
    case_dir = output_dir / name
    plot_loss(history, case_dir / "loss.png")
    plot_poisson_solution(problem, model, case_dir / "solution.png")
    return history["total_loss"][-1]


def main() -> None:
    args = parse_args()
    cases = [
        ("few_points", 32, 32, 1e-3),
        ("more_points", 128, 32, 1e-3),
        ("wider_network", 128, 64, 1e-3),
        ("larger_lr", 128, 32, 5e-3),
    ]

    for name, n_interior, width, learning_rate in cases:
        final_loss = run_case(name, n_interior, width, learning_rate, args.epochs, args.output_dir)
        print(f"{name}: final_loss={final_loss:.6e}")


if __name__ == "__main__":
    main()
