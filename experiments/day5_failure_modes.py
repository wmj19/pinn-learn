import argparse
from pathlib import Path

from _bootstrap import ROOT

import torch

from pinn_learn.models import MLP
from pinn_learn.plotting import plot_loss, plot_poisson_solution
from pinn_learn.problems import Poisson1D
from pinn_learn.training import TrainConfig, train_pinn


def parse_args():
    parser = argparse.ArgumentParser(description="Day 5: observe common PINN failure modes on Poisson 1D.")
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "day5_failure_modes")
    return parser.parse_args()


def run_case(name: str, problem: Poisson1D, model: MLP, config: TrainConfig, output_dir: Path) -> None:
    history = train_pinn(problem, model, config)
    case_dir = output_dir / name
    plot_loss(history, case_dir / "loss.png")
    plot_poisson_solution(problem, model, case_dir / "solution.png")
    print(f"{name}: final_loss={history['total_loss'][-1]:.6e}")


def main() -> None:
    args = parse_args()

    torch.manual_seed(42)
    run_case(
        "balanced",
        Poisson1D(n_interior=128),
        MLP([1, 32, 32, 1]),
        TrainConfig(epochs=args.epochs, learning_rate=1e-3, log_every=max(1, args.epochs // 3)),
        args.output_dir,
    )

    torch.manual_seed(42)
    run_case(
        "boundary_underweighted",
        Poisson1D(n_interior=128),
        MLP([1, 32, 32, 1]),
        TrainConfig(
            epochs=args.epochs,
            learning_rate=1e-3,
            log_every=max(1, args.epochs // 3),
            loss_weights={"boundary_loss": 0.01},
        ),
        args.output_dir,
    )

    torch.manual_seed(42)
    run_case(
        "too_few_points",
        Poisson1D(n_interior=8),
        MLP([1, 32, 32, 1]),
        TrainConfig(epochs=args.epochs, learning_rate=1e-3, log_every=max(1, args.epochs // 3)),
        args.output_dir,
    )


if __name__ == "__main__":
    main()
