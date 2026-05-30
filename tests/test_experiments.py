import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def run_experiment(script: str, output_dir: Path):
    return subprocess.run(
        [
            sys.executable,
            str(ROOT / "experiments" / script),
            "--epochs",
            "1",
            "--output-dir",
            str(output_dir),
        ],
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )


def test_core_experiments_run_with_one_epoch(tmp_path: Path):
    scripts = [
        "day2_poisson_1d.py",
        "day4_heat_1d.py",
        "day6_inverse_heat_1d.py",
    ]

    for script in scripts:
        result = run_experiment(script, tmp_path / script.removesuffix(".py"))
        assert result.returncode == 0, result.stderr
