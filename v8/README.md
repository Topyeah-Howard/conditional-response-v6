# V8 · Selective local refinement

V8 predicts Bus or Van from a single RGB photograph. It can spend additional computation on up to six local windows and check the geometry of uncertain silhouettes. No camera parameters, annotations or supplied masks are needed for ordinary inference.

[Results](TEST_RESULTS.md) · [Per-group measurements](results/summary.csv) · [Paired controls](results/controls.csv) · [Offline dashboard](comparison.html)

## Main result

Across the three groups (500 images in total), V8 adaptive averaged 12.94 ms per image and classified 421 correctly. A same-run V7 baseline averaged 16.97 ms and classified 410 correctly. On the 100 previously unused photos, V8 classified 80 correctly and V7 classified 81 correctly. The strongest evidence is for lower average latency and the usefulness of local detail. The tests do not establish that the learned ranking beats a static ranking or that V8 is consistently more accurate than V7.

The dashboard displays precomputed silhouettes and the order of the high-resolution windows. Use its filters to inspect corrections, errors and disagreements with the static policy. A displayed silhouette may have been computed offline even if the timed pipeline stopped before segmentation. The original photos are excluded.

## Try it offline

Use Python 3.12. Run from this directory. Install dependencies once. The small PNG is a synthetic warm-up example. Use a photograph of a prominent vehicle for meaningful classification.

```bash
python -m pip install -r requirements.txt
python -m unittest -v
python predict.py warm.png
python predict.py warm.png --mode fast
python predict.py warm.png --mode rank3 --views demo
python predict.py example.png --mask-only --views reconstruction
python results8.py
```

The JSON trace lists the forced first choice, the decision with ambiguity allowed, stage margins and selected windows in execution order. A positive margin favors Van. Scores are uncalibrated. Each box is a half-open rectangle in processed image pixels, ordered left, top, right, bottom. The input size and original size are included. With --views the program also writes a trace and, if available, normalized silhouette predictions for the observed view and ±35° offsets. Requesting a visualization can trigger extra work after classification. Returned geometry is a hypothesis under the inherited body model. No real hidden view or metric dimension was verified in this study.

## Computation policy

1. Score a 96 × 96 whole-image preview. An early decision can bypass segmentation. Otherwise run the frozen V6 vehicle segmenter, expand its box by about 4% per side and fall back to the whole image for a very small region.
2. Read a 96 × 96 region preview and nine 24 × 24 candidate windows from a shared 60 × 60 thumbnail. Each window spans 40% of the region width and height. Window origins are at 0%, 30% or 60% of each dimension. Adjacent windows overlap. Their identifiers run from 0 to 8 in row-major order.
3. Estimate each window's priority using its training-fold class separation and the strength of its low-resolution response on the current image. The rank score is log(prior) + 0.10 × min(2, absolute preview margin). The prior is the mean held-out accuracy of a horizontal position pair minus 0.5, floored at 0.02. The positions are geometric. There are no mirror, window, wheel or door annotations.
4. When the overview remains uncertain, compute detailed descriptors on the three highest-ranked windows. If needed, add three more without recalculating the first three. Each selected region uses 96 × 96 and 48 × 48 samples. At the finer setting, 12 cells across 40% of the image region correspond to about 30 cells across the full region, versus 12 on the overview. Unselected windows receive no fine descriptor. The coverage metric uses the exact union of selected rectangles relative to the proposed crop and includes zeros for early exits. It excludes preview and mask computation.
5. Features include orientation histograms, local gradient correlations, a deterministic random nonlinear expansion, reflected pooling and contrast profiles. Linear ridge estimators provide overview, preview and fine evidence. Logistic models combine the margins at each stage. Symmetric side positions share regressors. V8 changes the representation as well as the computation policy, so comparing V8 to V7 alone cannot isolate the effect of selective processing.
6. The absolute stopping thresholds for the global, preview and first three-window stages are 3.0, 1.5 and 2.0 in adaptive mode. Fast mode changes the first threshold to 1.5. The empirical 90th percentile for Bus and 10th percentile for Van define the overlap region. Uncertain cases may trigger the existing multi-hypothesis 3D projection check. A visible IoU below 0.70 leads to an unresolved verdict. The geometry check never overrides a forced first choice.

## Modes and checks

- **adaptive** is the default. **fast** permits more thumbnail-only decisions.
- **global** stops after the whole-image thumbnail. **base** runs through the object previews.
- **fixed** uses the three highest location priors. **rank3**, **rank6** and **all** compute three, six or nine detailed windows on every image. These diagnostic modes always return a first-choice label.
- **audit.py** replays both routed modes and verifies each prediction and window order. It tests preview-only decisions under the same early exits and a fixed ranking under the same image-level budget and combination head. The separately fitted fixed-three baseline is a different control.
- **results8.py** regenerates the English report, summary CSVs and interactive dashboard from the saved measurements. Optional browser checks use Playwright and Chromium at /usr/bin/chromium.

## Repeat fitting and evaluation

Use a separate copy. These steps overwrite local weights or results. Input restoration needs network access. The manifest pins 1,100 photographs by ID, original JPEG digest and processed PNG digest. PNG encoders may vary across platforms.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1
python restore.py
python train_local.py
python fit8.py
python calibrate8.py
python bench8.py
python audit.py
python results8.py
python -m unittest -v
```

The training set contains 600 images from the prior V7 classifier training set, including 400 previously used to fit the frozen V6 segmenter. The V7 and V8 classifiers use the same training images. The frozen V7 reference, inverse model and segmenter are included. Training the V8 classifiers uses no evaluation pixels. Five-fold scores on the training set support window ranking, score combination and gate selection. They serve as tuning estimates. The gate search minimizes a latency proxy subject to accuracy and log-loss tolerances in calibrate8.py. The fast mode allows a larger tolerance. The policy was frozen before running all three evaluation groups.

The first 300 test and 100 validation images follow V7. The additional 100 test photos use the first 50 eligible images per class in the remaining official test pool in the same deterministic hash order, excluding previous project IDs and matching JPEG digests. Eligible examples have Bus or Van segmentation annotations, a target box covering at least 20% of the frame and no conflicting label from the other class. All images retain the background. The test does not assess unknown classes, small targets, operational use or multi-object separation. Near duplicates and contextual correlations remain possible.

[Open Images V5](https://storage.googleapis.com/openimages/web/download_v5.html) annotations by Google and contributors are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This study selects labels for two vehicle categories. The displayed silhouettes come from the segmenter. Rights and attribution for photographs follow the individual sources. The archive contains no original photographs.
