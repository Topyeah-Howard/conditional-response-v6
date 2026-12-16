# Conditional response perception · V6–V17

V12 divides each image into 256 tiles and spends extra computation on uncertain boundaries and regions that have changed. On **540 Open Images photographs**, refining 64 tiles instead of all 256 cut mean segmentation time by **46.3%**. Foreground overlap stayed nearly identical, while full refinement produced slightly sharper boundaries.

[Full V12 test report](v12/TEST_RESULTS.md) · [Code and model weights](v12/) · [Offline attention viewer](v12/attention.html) · [Experiment history](EXPERIMENTS.md)

**New in V13–V17.** How can an observer use motion to group pixels, predict a new view and decide whether to change a memory? The [simulation results](#from-camera-motion-to-selective-memory) follow the V12 photo benchmarks. Start with the [reproduction guide](docs/REPRODUCING.md) or the [research notes on evidence and conflicting memories](docs/MEMORY.md).

## V12 foreground segmentation on real photographs

The test covers 300 bus and van photos, 160 photos from eight other training categories and 80 photos from four held-out categories. Mask IoU measures overlap with the annotated foreground. Boundary F1 measures how closely the predicted outline follows the annotated edge.

| Method | Tiles refined | Mask IoU | Boundary F1 | Mean time per image |
|---|---:|---:|---:|---:|
| V11 baseline | — | 61.96% | 27.61% | 9.75 ms |
| V12 coarse only | 0 | 63.62% | 29.00% | 16.78 ms |
| V12 uniform sampling | 64 | 63.77% | 30.29% | 22.63 ms |
| **V12 adaptive attention** | **64** | **63.93%** | **32.45%** | **22.55 ms** |
| V12 full refinement | 256 | 63.90% | 33.30% | 41.97 ms |

**Where attention helped.** With the same 64-tile budget, adaptive selection improved boundary F1 by **2.16 percentage points** over uniform sampling (paired 95% interval +1.58 to +2.71). The IoU gain was only 0.16 points (−0.32 to +0.65), so the evidence for better overall overlap is inconclusive. V11 remained the fastest single-image method.

Timing covers segmentation of decoded RGB on one Intel Xeon Platinum 8573C CPU thread after warm-up. [Pooled results and intervals](v12/results/pooled.csv) · [Results by category group](v12/results/summary.csv)

## How much work can V12 reuse across frames?

The test used **24 controlled sequences totaling 384 frames**. We transformed still images to simulate noise, moving occluders, horizontal pans and scene cuts. Performance on recorded video remains untested.

| Policy | Mean tiles refined per frame | Mask IoU | Mean latency | P95 latency |
|---|---:|---:|---:|---:|
| Full refinement | 256.0 | 83.52% | 40.28 ms | 43.96 ms |
| Adaptive, history reset each frame | 64.0 | 83.16% | 20.62 ms | 22.82 ms |
| Uniform sampling with memory | 36.8 | 82.14% | 14.85 ms | 23.21 ms |
| **Adaptive attention with memory** | **36.8** | **83.14%** | **14.85 ms** | **23.21 ms** |

Reusing earlier measurements cut mean latency by **28.0%** relative to resetting the adaptive policy each frame. P95 latency increased slightly. On 96 exact repeats, V12 refined just nine tiles per frame and averaged **4.31 ms**. [Results by event](v12/results/events.csv)

### When a second vehicle appears

For 18 simulated vehicle pairs, we reversed which vehicle appeared first. Each pair ended with exactly the same image in both trials. Across 36 trials, newly refined tiles covered **99.28% of the arriving vehicle** and **33.50% of the earlier vehicle**. Without memory, both received 89.50% coverage.

Coverage measures where the model spent computation. The default single-region mask retained only 66.38% of the arriving vehicle's pixels. Keeping multiple foreground regions raised the combined two-vehicle IoU from **54.09% to 87.52%**. This optional mode does not track individual identities. [Arrival results](v12/results/arrival_summary.csv)

## Where missing-part projection still fails

We removed both mirrors from simulated vehicles and used the V11 projector to predict their original positions. A hit requires a center error of at most 0.10 after scaling horizontal and vertical offsets by vehicle width and height. The table reports **mirror localization**, separate from segmentation and vehicle classification.

| Foreground input | Procedural textures · 432 views | Blurred JPEG composites on photo backgrounds · 144 views |
|---|---:|---:|
| V11 RGB | 7.03% | 7.83% |
| V12 coarse only | 76.04% | 12.44% |
| **V12 adaptive attention** | **89.30% (559/626)** | **9.22% (20/217)** |
| Supplied reference mask | 88.34% | 88.48% |

The coarse model trained on similar textures already accounted for most of the first gain. On the harder composites, supplying the true foreground raised the hit rate from 9.22% to 88.48%. **Foreground extraction under unfamiliar conditions remains the main limitation.** The second experiment changed the vehicle models, background, blur and compression together, so it cannot isolate any one cause.

## Try V12

After cloning, open [v12/attention.html](v12/attention.html) locally. Reverse the vehicle order and inspect frame six to see how history changes the sampling pattern. Toggle the component union to compare foreground errors.

To reproduce the arrival example from the repository root with Python 3.12, run the following commands.

```bash
python -m pip install -r v12/requirements.txt
cd v12
python -m unittest -v
python predict.py before.png before.png before.png before.png before.png after.png --multiple --out demo
```

In the output overlays, amber marks newly refined tiles and cyan traces the dominant foreground. The optional union mask is saved separately. See the [V12 guide](v12/README.md) for training and benchmark reproduction.

## From camera motion to selective memory

V13–V17 use controlled simulations. Each directory is a standalone experiment. An IoU for several simulated panels and the foreground IoU for a photograph answer different questions.

| Experiment | What the test established | Evidence |
|---|---|---|
| [V13 · Spatial structure](v13/) | Recovered the depth order of 99.64% of accepted cross-panel pairs. Only 63.17% of initial corners were accepted. | [Report](v13/TEST_RESULTS.md) · [Viewer](v13/space.html) |
| [V14 · Pixel groups](v14/) | With a stored map, one new image reached 85.26% matched IoU at 74.11% coverage. Forcing all pixels into known groups hid a new occluder. | [Report](v14/TEST_RESULTS.md) · [Inspector](v14/groups.html) |
| [V15 · Temporal decoder](v15/) | Learning from RGB improved forecast MAE from 9.45 to 8.23 over the geometric baseline. A fixed averaging control reached 8.21. | [Report](v15/TEST_RESULTS.md) · [Inspector](v15/signals.html) |
| [V16 · Online correction](v16/) | All 36 full sensor blackouts left the learned state and measured history unchanged. Guarded selection preserved old performance by keeping a reference model. | [Report](v16/TEST_RESULTS.md) · [Replay](v16/evidence.html) |
| [V17 · Selective memory](v17/) | Three checks per active round recovered 128 persistent changes and corrected 96 provisional errors in the standard test. Longer disturbances could still cause false writes. | [Report](v17/TEST_RESULTS.md) · [Replay](v17/attention.html) |
| [V17 · Context](v17/context/) | A learned relation filtered local drift but also deferred genuine independent movement. A second viewing direction resolved the constructed ambiguity. | [Report](v17/context/TEST_RESULTS.md) · [Data](v17/context/results/summary.csv) |
| [V17 · Training review](v17/review/) | A simulated review policy retained eight exceptions as cases and excluded 16 faults. Rebuilding after withdrawal reproduced the clean model hash. | [Report](v17/review/TEST_RESULTS.md) · [Review page](v17/review/review.html) |

### Try a memory experiment

Open [the V17 replay](v17/attention.html) locally after cloning. Pick a region marked **Change**. Compare **Exclude changes** and **Refocus in round 7**. Until the region receives attention, the stored response stays fixed. To run the spaced-check experiment from the repository root with Python 3.12, use

```bash
python -m pip install -r v17/requirements.txt
cd v17
python run.py --case stress --policy spaced --out example
```

Inspect `example/history.csv` for the fine checks, pending evidence and actual rewrites. Use a fresh output folder on each run. The [experiment log](EXPERIMENTS.md) links the methods, failure cases and follow-up tests.

## Earlier experiments

| Version | Question | Results |
|---|---|---|
| [V6](v6/) | How far can one silhouette take recognition? | [Vision model comparison](compare6/V6_COMPARISON.md) |
| [V7](v7/) | When does extra RGB detail help? | [Precision and training controls](v7/TEST_RESULTS.md) |
| [V8](v8/) | Which regions need detailed measurements? | [Local refinement](v8/TEST_RESULTS.md) |
| [V9](v9/) | Can landmarks predict other parts? | [Original study](v9/TEST_RESULTS.md) |
| [V10](v10/) | Can each region use a different precision? | [Original study](v10/TEST_RESULTS.md) |
| [V11](v11/) | Can visible parts locate a missing mirror? | [Corrected projection study](v11/TEST_RESULTS.md) |

> **Correction.** The original V9 and V10 synthetic mirror removal sometimes left indicator lights visible. Use the [V11 replay](v11/results/legacy_audit.csv) for corrected historical scores. Photo classification is unaffected.

To check every version offline, install the root `requirements.txt` and run `python verify_versions.py` from the repository root. For V13–V17 and both supplements, use `python verify_versions.py --recent` after installing `v14/requirements.txt`. The [reproduction guide](docs/REPRODUCING.md) explains how to regenerate results in a separate copy.

<details>
<summary>Original V6 recognition benchmark and setup</summary>

V6 finds one prominent foreground object using local image responses. For vehicle recognition, a small classifier reads the resulting outline and predicts **Bus** or **Van**. This repository contains the segmentation experiments and the CPU comparison against CLIP, SigLIP and SigLIP 2. All project weights, evaluation records and offline summaries are included.

[Recognition report](compare6/V6_COMPARISON.md) · [Segmentation study](v6/README.md) · [Benchmark instructions](compare6/README.md) · [Recognition CSV](compare6/summary.csv)

### What the experiments found

On 300 Open Images test photographs, the vehicle model correctly classified 186 images in an average of 9.28 ms per image. CLIP ViT-B/32 classified 269 correctly in 70.87 ms. The largest accuracy gap for V6 came from vans, with 76 of 150 classified correctly.

| Model | Accuracy | Mean latency | CPU time for 300 images |
|---|---:|---:|---:|
| V6 vehicle | 62.00% | 9.28 ms | 2.67 s |
| V6 mixed (default) | 58.00% | 10.47 ms | 2.80 s |
| CLIP ViT-B/32 | 89.67% | 70.87 ms | 20.27 s |
| SigLIP B/16 | 95.00% | 266.85 ms | 78.55 s |
| SigLIP 2 B/16 | 94.00% | 269.61 ms | 79.89 s |
| CLIP ViT-L/14 | 98.00% | 1,039.52 ms | 308.01 s |

These timings start with decoded RGB and include all model-specific steps through classification. A separate segmentation experiment measured 7.53 ms for the vehicle model to produce a mask alone. Open [comparison.html](v6/comparison.html) locally to explore mask errors across 540 images and 27 illustrated examples.

### Quick start

Use Linux and Python 3.12 for the benchmark. Run these commands from the repository root.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run_tests.py
```

After installation, the tests and the following examples work offline. The included PNG is a synthetic warm-up input. Replace it with a photograph of a single large vehicle to try the classifier.

```bash
python v6/segment.py benchmark/frozen/example.png mask.png --model vehicle400_0.npz
python compare6/predict.py benchmark/frozen/example.png --model vehicle400
```

The mask uses white for the foreground. The classification command defaults to the mixed model and returns `bus`, `van` or `undecided` if a usable contour is missing. This is a closed two-class experiment. It cannot reliably reject other objects, identify a vehicle's service status or separate multiple instances.

### Repository guide

| Directory | Contents |
|---|---|
| [v6](v6/) | Segmentation, training, model weights, annotations manifest, per-image scores and offline visualization |
| [compare6](compare6/) | Single-image prediction, eight measured configurations, refitted classifiers and statistical analysis |
| [benchmark](benchmark/) | Shared RGB selection, input checksums, ONNX inference, asset restoration and historical comparison records |

This standalone release preserves the V6 experiment from commit `d894041` of the original project. Reproducing it requires no checkout of that project. The [benchmark guide](compare6/README.md) explains how to restore external assets and rerun the full comparison in a separate working copy.

</details>

## Data and attribution

Google and Open Images contributors provide [Open Images V5](https://storage.googleapis.com/openimages/web/download_v5.html). The segmentation annotations are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The dashboard converts selected annotations into error maps. Photo rights and attribution follow the individual sources. Original photographs and third-party pretrained weights are excluded. The experiment guides link to the model providers and describe checksum verification.
