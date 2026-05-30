from pathlib import Path
import os
import tempfile

_CACHE_DIR = Path(tempfile.gettempdir()) / "pinn-learn-cache"
_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_CACHE_DIR / "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(_CACHE_DIR / "xdg"))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import torch


def plot_loss(history: dict[str, list[float]], path: str | Path) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 4))
    for name, values in history.items():
        ax.plot(values, label=name)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_yscale("log")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    return output_path


def plot_poisson_solution(problem, model, path: str | Path, points: int = 200) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    x = torch.linspace(0.0, 1.0, points).reshape(-1, 1)
    with torch.no_grad():
        pred = model(x)
        exact = problem.exact_solution(x)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(x.numpy(), exact.numpy(), label="exact")
    ax.plot(x.numpy(), pred.numpy(), "--", label="PINN")
    ax.set_xlabel("x")
    ax.set_ylabel("u(x)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    return output_path


def plot_heat_slice(problem, model, path: str | Path, t_value: float = 0.5, points: int = 200) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    x = torch.linspace(0.0, 1.0, points).reshape(-1, 1)
    t = torch.full_like(x, t_value)
    xt = torch.cat([x, t], dim=1)
    with torch.no_grad():
        pred = model(xt)
        exact = problem.exact_solution(xt)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(x.numpy(), exact.numpy(), label=f"exact t={t_value}")
    ax.plot(x.numpy(), pred.numpy(), "--", label="PINN")
    ax.set_xlabel("x")
    ax.set_ylabel("u(x, t)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    return output_path
