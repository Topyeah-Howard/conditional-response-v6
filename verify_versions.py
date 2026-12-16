"""Run offline checks with each release isolated in its own process."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--recent", action="store_true", help="Run V13–V17 and both V17 supplements only"
    )
    args = parser.parse_args()
    env = os.environ.copy()
    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS", "OMP_NUM_THREADS"):
        env[name] = "1"
    suites = [f"v{i}" for i in range(13 if args.recent else 6, 18)]
    suites.extend(["v17/context", "v17/review"])
    for suite in suites:
        directory = ROOT if suite == "v6" else ROOT / suite
        command = ["run_tests.py"] if suite == "v6" else ["-m", "unittest", "-v"]
        print(f"Running {suite} offline checks", flush=True)
        subprocess.run([sys.executable, *command], cwd=directory, env=env, check=True)
    print("All selected release checks passed.")


if __name__ == "__main__":
    main()
