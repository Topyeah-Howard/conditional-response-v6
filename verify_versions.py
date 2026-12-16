"""Run all offline checks with each release isolated in its own process."""
from pathlib import Path
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    env = os.environ.copy()
    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS", "OMP_NUM_THREADS"):
        env[name] = "1"
    for v in range(6, 13):
        directory = ROOT if v == 6 else ROOT / f"v{v}"
        args = ["run_tests.py"] if v == 6 else ["-m", "unittest", "-v"]
        print(f"Running V{v} offline checks", flush=True)
        subprocess.run([sys.executable, *args], cwd=directory, env=env, check=True)
    print("All release checks passed.")


if __name__ == "__main__":
    main()
