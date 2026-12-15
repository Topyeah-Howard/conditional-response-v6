"""Run the offline segmentation tests, paired comparisons and report checks."""

from pathlib import Path
import os
import subprocess
import sys
import tempfile
import shutil

root = Path(__file__).resolve().parent
env = os.environ.copy()
for key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMBA_NUM_THREADS",
    "MKL_NUM_THREADS",
):
    env[key] = "1"


def run(directory, *args):
    subprocess.run([sys.executable, *args], cwd=directory, env=env, check=True)


def main():
    run(root / "v6", "-m", "unittest", "-v")
    run(root / "compare6", "verify.py", "--offline")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        source = root / "compare6"
        shutil.copytree(source / "data", path / "data")
        shutil.copy(source / "summarize.py", path)
        run(path, "summarize.py")
        for name in ("summary.csv", "V6_COMPARISON.md"):
            if (path / name).read_text() != (source / name).read_text():
                raise RuntimeError(f"Regenerated file differs from {name}")
    print("Offline tests and benchmark report checks passed.")


if __name__ == "__main__":
    main()
