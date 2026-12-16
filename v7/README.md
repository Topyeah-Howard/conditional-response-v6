# V7 · Adaptive conditional responses

A CPU research prototype for Bus vs. Van recognition. Read [the results](TEST_RESULTS.md) and open [the interactive comparison](comparison.html) locally. The dashboard lets you switch between the two splits and inspect recall, intrusion and processing time as S varies.

V7 keeps the original V6 vehicle segmenter. It adds multi-scale directional measurements from the RGB image, separate vocabulary and projection resolutions, a learned stopping rule, and bounded geometric review for uncertain decisions. No camera parameters are required. One photograph may support multiple poses and body shapes.

## Offline use

Use Python 3.12 and run from the extracted directory. No network is needed for inference or tests after installing dependencies. The bundled warm-up PNG is synthetic. Replace it with a photograph for ordinary classification.

```bash
python -m pip install -r requirements.txt
python -m unittest -v
python predict.py warm.png
python predict.py warm.png --mode s_8
python predict.py example.png --mask-only --views views
python report.py
python dashboard.py
```

For an RGB photograph use `python predict.py vehicle.jpg --views views`. The optional directory receives normalized binary masks for the input, completion, and two views offset by 35 degrees. The first call may compile Numba functions. This example uses [an incomplete outline](example.png) and its [candidate parameters](demo.json).

| Observed | Estimated completion | −35° | +35° |
|---|---|---|---|
| ![Observed](demo/observed.png) | ![Completion](demo/completion.png) | ![Minus 35](demo/minus35.png) | ![Plus 35](demo/plus35.png) |

- **top** is the forced first choice when a signal exists. **verdict** can also return overlap or unresolved in adaptive mode. Overlap means both empirical acceptance sets include the score. It does not establish agreement among human annotators.
- **stage** is the final local grid size. The trace records signed margins at computed stages. Positive values favor Van. They are uncalibrated ranking scores.
- **geometry** reports whether projection was attempted and whether it explained the observed outline. A prior-conditional result is one possible reconstruction. Parameters encode length/height, width/height, front and rear slopes, waist height ratio, roof extension ratio, azimuth, elevation and relative distance. Angles are in degrees. No absolute size, material or physical state is inferred.
- **Modes** include v6, coarse, shape, fixed grids s_4 through s_32 at the tested levels, visual (adaptive 2D), full (all four scheduled 2D stages for the 600-image fit), adaptive (default, including conditional geometric review) and forced (experimental geometry vote on reviewed cases). The 200-image classifier is available with --train-size 200. The silhouette-only input path estimates geometry independently of classification.

## Algorithm and calibration

1. Compute a V6 foreground mask and an 8-byte-equivalent silhouette signal. The in-memory outline array holds 16 unpacked 4-bit values. Neither fit met the training-fold criterion for a reliable outline-only exit. The next stage adds occupancy, aspect and profile information.
2. Measure gradient histograms and neighboring orientation correlations on a square S × S cell grid with 8 pixels per cell. Pool horizontal reflections and three height bands. Preserve the object crop and a complete image view so the classifier can use details outside imperfect masks. Background correlations may influence predictions. Train one linear ridge model per grid. These are local directional measurements without named part detectors.
3. Compute five-fold training predictions for the two shape forests, local models and the geometry forest. Logistic models combine the margins. This calibration reuses training folds for model selection. Only the separate evaluation splits measure performance. The operating criterion requires at least 70% recall in each class and accuracy within four percentage points of the best tested grid. The settings are engineering choices. Bands group adjacent passing grid samples only. No interpolation is assumed. The 600-image fit retained 4, 8, 16, 24 and 32. Up to four spread-out settings are scheduled, giving 4, 8, 24 and 32. The 200-image fit retained 12, 24 and 32.
4. Stop when the absolute combined margin reaches 1.25 or all scheduled stages have run. The training search minimizes a grid-area cost proxy within one point of the final stage. The Bus upper limit and Van lower limit come from the 90th and 10th class-conditional percentiles. The policy JSON files contain all thresholds and per-grid training-fold rates.
5. For small final margins, estimate up to eight modes using a fixed inverse forest trained on synthetic bodies. Render plausible modes at 96 × 96 independently of the classification grid. Score by prior mass times exp(10 × (visible IoU − 1)). Skip remaining candidates only when their prior bound cannot reach half the best score and at least two hypotheses were tested. Compare projected directional support at −10°, 0° and +10°. Unknown columns between observed regions are excluded from overlap. A reviewed fit under 0.70 yields an unresolved verdict. The geometric classifier failed the training screen (at least 55% standalone accuracy and more corrections than harms), so it cannot override the first choice. The forced diagnostic records the alternative in the prediction CSV.

## Data and reproduction

The package includes the frozen V6 segmenter, original classifier, inverse model, synthetic test views, new heads, policies, input hashes and measurements. The commands below restore the pinned RGB photos and retrain only the V7 classifiers. Use a separate copy because these commands replace recorded outputs. Reserve about 2 GiB of disk space and several GiB of RAM.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
python restore.py
python extract.py
python fit.py
python calibrate.py
python evaluate.py test holdout
python profile_grid.py
python geometry_check.py
python report.py
python dashboard.py
```

The original 300 images and classifier training set of 200 follow the V6 vehicle benchmark. An additional 400 training photos were previously used for fitting the frozen segmenter. The new split uses 50 Bus and 50 Van images from the official validation partition. Candidate order uses SHA-256 of the string CRF-OI-v1- followed by the image ID. Samples have one of the two target labels, a target box covering at least 20% of the frame, and distinct JPEG digests. Multiple instances and other classes can occur. The manifest fixes IDs and digests. Different image encoders can affect exact PNG checksums.

[Google Open Images V5](https://storage.googleapis.com/openimages/web/download_v5.html) annotations by Google and contributors are provided under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Selected labels were converted to binary categories. Photograph licenses and attribution follow the individual sources. Original photographs are excluded. Optional UI tests use Playwright and Chromium. The 3D inverse and simulation tests are inherited from the earlier project. This is a two-class experiment on prominent vehicles and does not measure open-world recognition.
