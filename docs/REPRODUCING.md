# Reproducing the conditional response experiments

The repository contains independent experiments. Start with a single release if you want to inspect a particular claim. V12 measures foreground segmentation on photographs. V13–V17 use simulations with different camera models and input formats. There is no automatic conversion between them.

[Results overview](../README.md) · [Experiment history](../EXPERIMENTS.md) · [Interpretation and open questions](MEMORY.md)

## Set up and test

Use Linux, Bash and Python 3.12. Record the commit hash with your results. From the repository root, the following commands install the dependencies for V13–V17 and both supplements.

~~~bash
git rev-parse HEAD
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r v14/requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
python verify_versions.py --recent
~~~

For all releases, install the root dependencies in the same environment and run the full check.

~~~bash
python -m pip install -r requirements.txt
python verify_versions.py
~~~

After installation these checks run offline. Each suite starts in a fresh process so modules with the same filename stay isolated. This release has 64 recent tests and 123 across all releases. A successful run ends with `All selected release checks passed.` The checks exercise the code and stored artifacts. Full training and benchmark runs are separate.

To explore the precomputed results without installing Python, clone the repository and open the linked HTML files locally. GitHub's file viewer displays their source. Start with [V12 attention](../v12/attention.html) or [V17 selective memory](../v17/attention.html).

## Follow a measurement through the examples

Run the blocks in order from the repository root in one shell. Each subshell changes directory only for that example. A temporary folder keeps your outputs separate from published results.

~~~bash
out=$(mktemp -d)
echo "$out"
(cd v13 && python run.py example --query 1.02 --out "$out/geometry")
~~~

**V13** uses eight exposures. Inspect `geometry/observation.json` for the recovered geometry and projection at 1.02 seconds. Timestamps are in seconds. Supply linear velocity in the initial camera frame in metres per second and angular velocity in the moving camera frame in radians per second. The motion stream must span the query. See the [clock and coordinate conventions](../v13/README.md).

~~~bash
(cd v14 && python run.py map example --out "$out/map" --point 78 62)
(cd v14 && python run.py query example/query.png --bank "$out/map/bank.npz" --out "$out/query" --point 42 57)
(cd v14 && python run.py query example/query.png --out "$out/cold" --point 42 57)
~~~

**V14** gets no pose for the query image. Compare the two `status.json` files. The map supplies camera calibration and scene features. Registration requires compatible intrinsics, image dimensions and visible overlap. The cold run groups pixels by appearance. Group ID zero is valid and −1 means unknown. [Map and query interface](../v14/README.md)

~~~bash
(cd v15 && python infer.py recording.npz --target 1.2 --out "$out/forecast.npz")
(cd v16 && python run.py recording.npz --out "$out/session" --forecast 2.9)
~~~

**V15 and V16** use different recordings. Both expect lateral velocity scaled by focal length. The [V15 forecast](../v15/README.md) returns RGB, response and local group IDs. [V16](../v16/README.md) also takes a Boolean validity mask. At frame index 7 the example reports `NO_OBSERVATION` and zero update steps. Inspect `session/state.npz` for the resumable state. Keep expectations separate from measurements when resuming.

~~~bash
(cd v17 && python run.py --case stress --policy spaced --out "$out/spaced")
(cd v17/review && python review.py --state "$out/active.npz" --page "$out/review.html")
~~~

**V17** starts with registered regions. The included stress example reports 33 fine checks and seven replacements. Inspect `spaced/history.csv` to see which checks changed memory. The last command creates a separate [review exercise](../v17/review/README.md) with zero approvals. It uses its own synthetic catalogue. Keep exported decisions and reviewer notes outside the repository. Use the same `--state` and `--page` paths when applying decisions to that session.

## Rebuild the reported measurements

Work in a disposable checkout. The following scripts can replace tracked results, weights and viewers. Run each row inside its linked directory, from left to right, with Python. Skip training if you want to evaluate the supplied weights.

| Protocol | Scripts in order |
|---|---|
| [V13 geometry](../v13/README.md) | `evaluate.py`, `clock_check.py`, `surface_check.py`, `viewer.py` |
| [V14 grouping](../v14/README.md) | `bench.py`, `change_test.py`, `viewer.py` |
| [V15 decoder](../v15/README.md) | `train.py`, `bench.py`, `comparisons.py`, `viewer.py` |
| [V16 correction](../v16/README.md) | `bench.py`, `stress.py`, `audit.py`, `viewer.py` |
| [V17 attention](../v17/README.md) | `bench.py`, `spacing.py`, `revisit.py`, `viewer.py` |
| [V17 context](../v17/context/README.md) | `train.py`, `experiment.py`, `learning.py`, `single.py` |
| [V17 review](../v17/review/README.md) | Optional `generate.py` to recreate the catalogue, then `benchmark.py` |

V16 includes copies of V15 decoder seeds 71–73. V17 and its context study include seed 71. The review study starts from the context network in `relation.npz`. Copies keep experiments independent. Retraining one directory does not refresh another. Check the shared starting points with

~~~bash
sha256sum v15/weights/decoder71.npz v16/weights/decoder71.npz v17/weights/decoder71.npz v17/context/weights/decoder71.npz
sha256sum v17/context/relation.npz v17/review/relation.npz
~~~

Compare the figures in each `TEST_RESULTS.md` with the corresponding tables under `results/`. Record CPU, thread count and library versions when comparing latency. Report coverage alongside error for methods that can abstain. V12 uses the [photograph protocol](../v12/README.md). The [V6 recognition comparison](../compare6/README.md) explains how to restore external photographs and pretrained models.
