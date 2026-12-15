# Reproduce the vehicle benchmark

Read the [recognition report](V6_COMPARISON.md) or open [summary.csv](summary.csv). All paths below assume a standalone checkout of this repository with the [root dependencies](../requirements.txt) installed. The original project and its earlier versions are unnecessary.

## Recalculate the published results offline

Run these commands from compare6. The verification script checks the image split, label counts, shared image order in the experiments and historical prediction records. The summary script recomputes metrics and rewrites the English report from the saved measurements.

```bash
python verify.py --offline
python summarize.py
```

The data directory has one CSV and one JSON file per model. Each row includes the photo ID, label, prediction, elapsed milliseconds and CPU milliseconds. The JSON files hold peak and resident memory, weight sizes, initialization times and CPU affinity. In summary.csv, only_model and only_v6 count cases where exactly one member of a pair was correct. Every pair uses the original vehicle400 configuration as the reference.

## Restore the inputs

Use a fresh working copy with several GiB available. Begin at the repository root. The commands need network access. Downloads include 500 Open Images photos, three quantized model pairs, the U²-NetP reference and the SigLIP 2 encoders. Input checksums cover the exact PNG encoding. Different image libraries can change the encoded bytes.

```bash
(cd benchmark && python restore.py)
(cd compare6 && python fetch.py && sha256sum -c siglip2.sha256)
```

The [manifest](../benchmark/manifest.json) pins 300 test photos and 200 separate training photos. The [asset hashes](../benchmark/assets.sha256) and [RGB hashes](../benchmark/pixels.sha256) protect the comparison from silent substitutions. [SigLIP 2](https://huggingface.co/onnx-community/siglip2-base-patch16-224-ONNX) has [separate checksums](siglip2.sha256). See the [data credits](../README.md#data-and-attribution).

## Repeat inference

Run these commands from compare6 after restoration. They replace the local timing records and diagnostic classifiers. Keep a separate checkout for the archived results.

```bash
set -e
for model in vehicle400 mixed800 B32 SigLIP SigLIP2 L14
do
    python measure.py "$model"
done
python adapt.py
python measure.py vehicle400_matched
python measure.py mixed800_matched
python verify.py
python summarize.py
```

The harness uses Linux CPU affinity and process memory counters. It runs one model per process with one thread. The recorded run pinned L14 to logical CPU 0 and the other models to CPU 1 in sequence. Sequential replay on a single core can produce different latency. Models use their own preprocessing and text encoding runs only once.

The two refitted classifiers use 200 training images and the same tree settings as the original classifier. They are stored separately from v6/transfer.npz. Full verification checks restored assets and compares the five previously recorded prediction sets by photo ID. SigLIP 2 and the two refitted classifiers are additional experiments with no earlier comparison records. The [verification log](verification.txt) records the original checks.
