import argparse
from pathlib import Path

from _bootstrap import ROOT

import torch

from pinn_learn.models import MLP


def parse_args():
    parser = argparse.ArgumentParser(description="Day 1: inspect the MLP used as a PINN solution model.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "day1_mlp_smoke")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)

    model = MLP([1, 16, 16, 1])
    x = torch.linspace(0.0, 1.0, 5).reshape(-1, 1)
    y = model(x)

    print("input x:")
    print(x)
    print("network output u_theta(x):")
    print(y.detach())
    print(f"parameters={sum(param.numel() for param in model.parameters())}")


if __name__ == "__main__":
    main()
