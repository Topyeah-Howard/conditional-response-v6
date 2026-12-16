# Conditional response perception · V6–V12

This repository follows a series of CPU experiments on vehicle recognition, missing-part projection and foreground attention. Each version includes its own source, fitted weights, test records and English report.

**[Experimental history](EXPERIMENTS.md) · [V12 quick start](v12/README.md) · [V12 results](v12/TEST_RESULTS.md) · [V6 comparison with vision models](compare6/V6_COMPARISON.md)**

| Version | Question | Results |
|---|---|---|
| [V6](v6/) | How far can one silhouette take recognition? | [Vision model comparison](compare6/V6_COMPARISON.md) |
| [V7](v7/) | When does extra RGB detail help? | [Precision and training controls](v7/TEST_RESULTS.md) |
| [V8](v8/) | Which regions need detailed measurements? | [Local refinement](v8/TEST_RESULTS.md) |
| [V9](v9/) | Can landmarks predict other parts? | [Original study](v9/TEST_RESULTS.md) |
| [V10](v10/) | Can each region use a different precision? | [Original study](v10/TEST_RESULTS.md) |
| [V11](v11/) | Can visible parts locate a missing mirror? | [Corrected projection study](v11/TEST_RESULTS.md) |
| [V12](v12/) | Where should a fixed attention budget go? | [Still images and controlled sequences](v12/TEST_RESULTS.md) |

> **Correction.** The original V9 and V10 synthetic mirror removal sometimes left indicator lights visible. Use the [V11 replay](v11/results/legacy_audit.csv) for corrected historical scores. Photo classification is unaffected.

## Try V12

Open [the attention viewer](v12/attention.html) locally after cloning. Use the order selector to compare identical images after different histories. To run the supplied example on Python 3.12, start from the repository root.

~~~bash
python -m pip install -r v12/requirements.txt
cd v12
python predict.py before.png before.png after.png --multiple --out demo
~~~

For all seven offline suites, install the root requirements and run `python verify_versions.py` at the repository root. Each version runs in a separate process. The original `python run_tests.py` still checks V6 alone. Use a separate copy for retraining because the experiment scripts can replace results. Open HTML files locally to use their interactive controls.

## Original V6 benchmark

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

### Data and attribution

Google and Open Images contributors provide [Open Images V5](https://storage.googleapis.com/openimages/web/download_v5.html). The segmentation annotations are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The dashboard converts selected annotations into error maps. Photo rights and attribution follow the individual sources. Original photographs and third-party pretrained weights are excluded. The experiment guides link to the model providers and describe checksum verification.
