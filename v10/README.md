# Conditional response perception V10

> **Historical correction from V11.** Some indicators remained visible in the original missing-mirror experiment. With the entire assembly removed, the replay scored 642 of 842 targets (76.25%). The original figures below are retained for reproducibility. See the [correction and protocol](../v11/TEST_RESULTS.md#correction-to-the-previous-mirror-removal-experiment) and [replay data](../v11/results/legacy_audit.csv).

V10 estimates a Bus or Van label and can return several candidate mirror projections from a single RGB image. A separate binary silhouette interface accepts no camera metadata. Each part may use its own sampling precision. Ambiguous cases can trigger a geometric check.

[Experiment report](TEST_RESULTS.md) · [Offline comparison](comparison.html) · [Recognition](results/summary.csv) · [Synthetic completion](results/geometry_summary.csv) · [Precision by region](results/precision.csv)

**Practical scope.** V10 improved projection of missing mirror locations on synthetic bodies. The new real-photo test did not establish improved classification over V9. Camera and motion estimates are conditional hypotheses. The system makes no material, stiffness or mass predictions.

## Quick start

Use Python 3.12 from the extracted directory. Model weights and two small test inputs are included. Open comparison.html directly to browse the measurements and all 576 new simulated views offline.

~~~bash
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest -v
python predict.py warm.png --views demo
python predict.py example.png --mask-only --views demo_mask
python trajectory.py demo/trace.json --times 0 0.25 0.5 1 --rates 25 1 0.1
~~~

Replace warm.png with a photo of one prominent vehicle. The mask interface expects white foreground on black. The RGB interface reduces the long side to at most 512 pixels. The optional view directory contains a trace, normalized silhouette projections and an overlay. Blue, amber and green rectangles correspond to S values of 6, 12 and 18. Pink circles indicate model hypotheses, including potentially invisible sides. Coordinates are in processed image pixels. Rectangles are half-open. The CLI retains the original size for rescaling.

- **adaptive** uses the main sequential policy. **fast** allows earlier exits. **economy** is an exploratory budget policy developed after the first measurements.
- **mixed** evaluates all stages with part-specific precision and weak-evidence rejection. **ungated** keeps low-quality proposals. **body** stops before wheel and mirror search.
- **s6**, **s12** and **s18** force the local precision for seven regions. The whole-image scene input and the geometric estimator are shared across these controls.

## Interpretation

The early scene head reads two whole-image scales. The frozen V6 segmenter proposes a dominant foreground. Two body bands and two end regions follow its bounds. A V9 HOG locator proposes a wheel. A separate shape estimator proposes potential mirror positions. The band and end names indicate sampling regions, without semantic localization ground truth. Each descriptor uses directional correlations, reflected pooling, contrast and edges sampled at 8S pixels per side. Each role and resolution has a fitted ridge classifier. Logistic heads combine their scores.

When evidence is weak, the system can omit a part. Quality combines local contrast and foreground support with the wheel response or the mirror hypothesis weight, visibility estimate and positional spread. These quality values are proxies. A supervised visibility label is available only in simulation. The source-pixel cap can force a scale below the training preference. Body and end regions also keep a coarse observation when the fine scale is used. The reported overlap interval is derived from training score quantiles. No metric size or true motion can be recovered uniquely from a still.

The geometry branch evaluates directional profiles at 12 samples and optionally 48. Two randomized tree ensembles predict body ratios, viewing conditions and part locations. Each tree votes for a projected front direction. Votes are grouped into as many as two pose modes. A split vote or high coordinate dispersion requests finer processing. Periodic Fourier models of order 3 or 12 describe mirror position versus signed azimuth, viewing elevation, inverse distance and body ratios. Each point combines 80% of the within-mode median with 20% of this continuous prior. Discrete mode changes can produce jumps. A lower-ranked hypothesis is retained when both modes receive votes.

In the trace, projection.candidates contains the V10 point estimates and their approximate weights. The top-level candidates and normalized completed silhouette come from the inherited V9 shape check. They can differ from the V10 hypotheses. A low shape fit can yield UNRESOLVED. Review does not alter the forced label. The trajectory utility uses V10 modes and evaluates hypothetical angular and distance changes. Its three rate inputs are azimuth degrees per second, elevation degrees per second and vehicle lengths per second. It starts at the observed point and smoothly decays the initial correction with displacement from the source pose. The path is relative to a moving body box and has no measured temporal validation.

## Rebuild and audit

The raw JSONL and CSV files permit offline rescoring without the photographs. Run the following in a separate copy to preserve the release. The last two commands regenerate tables and a self-contained page. The report discussion interprets the archived numbers and must be reviewed for a new experiment.

~~~bash
python restore.py
python simulate10.py
python cache10.py
python experts.py
python whole10.py
python calibrate10.py
python economy.py
python geometry_test.py
python bench10.py
python bench10.py --economy
python summarize.py
python report.py
python dashboard.py
~~~

The frozen V8 and V9 baselines, segmenter, inverse, part weights and cross-fitted wheel proposals are included. Optional fit_detectors.py regenerates wheel and plate proposals using train_parts.json. The V10 photo pipeline uses only the wheel detector. cache10.py produces a temporary feature matrix of about 271 MiB. Five training folds provide margins for head fitting and gate selection. These estimates support tuning and do not supply an independent nested test. Some training photos also trained the inherited segmenter. The real-photo test never supplies box, class or pose information to the estimator. Weights were fixed before primary scoring. The exploratory economy search followed the first evaluation.

For a quick audit, run summarize.py and report.py against the packaged results. The tests check input separation, frozen hashes, decision replay, routing, geometric totals and time-zero anchoring. Optional check_ui.py uses Playwright and Chromium installed at /usr/bin/chromium. Rebuilding from scratch may change floating-point results or timings on another platform.

## Data sources

[Open Images](https://storage.googleapis.com/openimages/web/download_v5.html) annotations from Google and contributors are provided under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This archive contains selected IDs, labels, filtered training annotations and derived records. Individual photographs retain their original licensing and are excluded. restore.py retrieves them from Open Images and verifies the pinned image digests. Image encoding differences can affect PNG hashes.

The original manifest contains 600 training and 500 previously evaluated photos. replication.json contains the V9 replication cohort. unseen.json holds a separate 400-photo cohort, 200 per label. Eligible examples from upstream training segmentation records have ID prefixes 0, 1 or 2, no competing target category and a largest target footprint of at least 20%. Earlier V6, V8 and V9 manifests were excluded by ID and JPEG hash. Candidates were ordered by a seeded SHA-256 key. fresh.py documents the original selection procedure with the upstream segmentation CSV and older V6 exclusion list. Those external files are unnecessary for restoration from the frozen manifests.

Procedural synthetic geometry is generated locally by fleet.py and scene.py. The training, previous and new series use disjoint body seeds. The renderer and parametric family are shared, limiting evidence for transfer to real photographs. Original and missing-part cases have identical camera framing. The synthetic tests never provide test angles or target points to prediction.

## Result files

- results/summary.csv and results/paired.csv give recognition metrics and discordant image counts. Each JSONL contains a record per image and method. The economy rerun uses the same 400 IDs as the unseen group.
- results/routing.csv distinguishes skipped stages, weak evidence and use of multiple precisions. results/precision.csv reports role-specific training-fold loss and class rates.
- results/geometry.csv and results/geometry_summary.csv report projection errors. The oracle column uses reference information after prediction. All main scores use the leading hypothesis.
- results/environment.json and results/economy_environment.json record model hashes and runtime details. Later trace exports also include the observed frame for trajectory queries.
