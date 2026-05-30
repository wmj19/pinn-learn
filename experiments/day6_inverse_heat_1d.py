import argparse
from pathlib import Path

from _bootstrap import ROOT

import torch

from pinn_learn.models import MLP
from pinn_learn.plotting import plot_heat_slice, plot_loss
from pinn_learn.problems import InverseHeat1D
from pinn_learn.training import TrainConfig, train_pinn


def parse_args():
    parser = argparse.ArgumentParser(description="Day 6: learn the heat equation diffusivity alpha.")
    parser.add_argument("--epochs", type=int, default=2000)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "day6_inverse_heat_1d")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(42)

    problem = InverseHeat1D(true_alpha=0.2, initial_alpha=0.1, n_interior=256, n_boundary=64, n_initial=64, n_observation=64)
    model = MLP([2, 48, 48, 48, 1])
    history = train_pinn(
        problem,
        model,
        TrainConfig(
            epochs=args.epochs,
            learning_rate=1e-3,
            log_every=max(1, args.epochs // 5),
            loss_weights={"data_loss": 5.0},
        ),
    )

    loss_path = plot_loss(history, args.output_dir / "loss.png")
    slice_path = plot_heat_slice(problem, model, args.output_dir / "slice_t_0_5.png", t_value=0.5)
    print(f"learned alpha={float(problem.alpha.detach()):.6f} true alpha={problem.true_alpha:.6f}")
    print(f"wrote {loss_path}")
    print(f"wrote {slice_path}")


if __name__ == "__main__":
    main()
