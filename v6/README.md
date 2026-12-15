# Foreground segmentation with local responses

Open [comparison.html](comparison.html) in a browser to explore three test groups. Each group shows nine examples ranked by IoU for the 800-image mixed model. The preview distinguishes missed foreground from extra background. The page works offline except for links to original photographs.

## Run on one photograph

From this directory, use Python 3.12 and the dependencies in requirements.txt. First use may trigger Numba compilation.

```bash
python -m pip install -r requirements.txt
python segment.py input.jpg mask.png --model vehicle400_0.npz
python segment.py input.jpg mixed-mask.png --model mixed800_0.npz
python -m unittest -v
```

The default model is mixed800_0.npz. Output dimensions match the input and white pixels mark foreground. The model targets one large object. Transparent objects, empty scenes and multiple instances remain difficult.

## Representation and training

The benchmark limits the longer image dimension to 512 pixels. At 192 × 192, V6 measures absolute directional gradients at 0°, 45°, 90° and 135°. A 48 × 48 grid combines multiscale directional responses, color contrasts, path costs to the image border and position. A supervised network with hidden widths 64 and 32 predicts foreground scores. Grayscale guidance refines edges. The final mask retains the connected component with the highest total score.

Each of five training sets uses three seeds, 76,800 sampled grid points per run and ten epochs. The same 80 calibration images set the threshold for each model. The position baseline thresholds an average of 800 training masks. Mean intersection over union (IoU) averages image scores over images and seeds. Paired intervals resample images 5,000 times after averaging over seeds. They measure variation within this sample.

| Training set | Vehicles (300) | Other categories (160) | Held-out categories (80) |
|---|---:|---:|---:|
| Position baseline | 62.68% | 39.88% | 45.57% |
| 100 vehicles | 71.35% | 38.77% | 56.94% |
| 200 vehicles | 72.63% | 37.58% | 53.69% |
| 400 vehicles | 74.20% | 41.15% | 56.18% |
| 200 vehicles and 200 other | 71.96% | 47.18% | 58.27% |
| 400 vehicles and 400 other | 72.92% | 48.46% | 59.54% |
| Pretrained U²-NetP | 87.49% | 65.79% | 73.97% |

With 400 additional nonvehicle images, mean IoU rose 3.36 percentage points for held-out categories and fell 1.28 points for vehicles. In a separate run, extra.py doubled the point budget to 192 points per image for 800 images. Mean IoU reached 73.04%, 48.52% and 59.79% in the three groups respectively. These results describe the current training setup.

Boundary F1 compares inner mask edges within a square neighborhood whose radius is 1% of the shorter dimension, rounded up. The 400-vehicle model scored 31.37% against 76.75% for U²-NetP. The frozen classifier trained on U²-NetP masks correctly labeled 186, 174 and 229 vehicles using the seed 0 vehicle model, mixed model and U²-NetP respectively. See the [recognition study](../compare6/V6_COMPARISON.md) for the separate classifier refit.

## Sample selection and timing

The [manifest](manifest.json) contains 1,420 distinct image IDs and JPEG digests. Boxes cover at least 20% of the frame. Training and calibration use hash-ordered candidates from the official training split with IDs beginning with 0, 1 or 2. The test split contains 150 Bus and 150 Van images plus 20 images per remaining category. The eight additional training categories are cat, dog, bird, horse, flower, bottle, guitar and coffee cup. The held-out targets are fish, fixed-wing aircraft, truck and cake. They could still occur in backgrounds. All V6 groups share calibration data, including nonvehicle targets. Only one annotated target counts as foreground. Near duplicates may remain.

On a Xeon Platinum 8573C, seed 0 models ran on one logical CPU in random order per vehicle image without sharing features. The pretrained reference ran in a separate single-thread process. After warm-up, the 400-vehicle model averaged 7.53 ms with P95 at 8.82 ms. The mixed model averaged 7.49 ms and U²-NetP averaged 363.60 ms. These measurements cover RGB to mask only. The original total_ms column adds separately measured means. The recognition study measures the complete pipeline in a single call.

## Reproduce

Run `python stats.py` to recompute [summary.csv](summary.csv) and [deltas.csv](deltas.csv) offline. The raw records are runs.csv, reference.csv, extended.csv, cost.csv and reference_cost.csv. Evaluation shares per-image features across models except in the independent timing runs. The optional check_ui.py uses Playwright and Chromium at /usr/bin/chromium.

For full training and evaluation, work in a disposable copy. Run the following from v6 after restoring [benchmark assets](../compare6/README.md). The commands overwrite local weights and results. The segmentation data require about 2 GiB of additional disk space. The [U²-NetP weights](https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2netp.onnx) are checked against the digest in benchmark/assets.sha256.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
python restore.py
python train.py
python extra.py
python timing.py
python evaluate.py
python reference.py ../benchmark/u2netp.onnx
python evaluate.py --ref
python stats.py
python report.py
```

The pinned manifest suffices for replay. The original selection routines in fetch_ann.py and source.py also document how the sample was constructed from the full [Open Images V5](https://storage.googleapis.com/openimages/web/download_v5.html) annotation files. Selecting a new sample requires the training annotations and the official test annotation CSV at benchmark/test-seg.csv. See the [data credits](../README.md#data-and-attribution).
