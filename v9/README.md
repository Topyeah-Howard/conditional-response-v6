# Conditional response perception V9

> **Historical correction from V11.** Some indicators remained visible in the original missing-mirror experiment. With the entire assembly removed, the replay scored 378 of 629 targets (60.10%). The original figures below are retained for reproducibility. See the [correction and protocol](../v11/TEST_RESULTS.md#correction-to-the-previous-mirror-removal-experiment) and [replay data](../v11/results/legacy_audit.csv).

An experimental Python implementation for vehicle part proposals, Bus versus Van classification and silhouette-conditioned mirror projection. The ordinary input is a single RGB image. No annotated boxes, supplied masks, camera parameters or timestamps are required.

[Experiment report](TEST_RESULTS.md) · [Offline viewer](comparison.html) · [Measurements](results/summary.csv) · [Paired comparisons](results/pairs.csv)

**Recommendation.** Retain V8 for classification. In 200 previously unused photographs V8 adaptive reached 82.0% at 14.17 ms per image and V9 adaptive reached 81.5% at 16.51 ms. The new part and mirror modules are useful for localization research. The strongest missing-structure result is confined to simulated silhouettes.

## Run locally

Use Python 3.12 from the extracted directory. The model files are included. Open comparison.html directly for the precomputed dashboard. The small warm-up image exercises the code path without requiring network access after installation.

~~~bash
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest -v
python predict.py warm.png --mode graph3 --views demo
python trajectory.py demo/trace.json --times 0 0.2 0.6 1.0 --rates 30 2 0.1
python predict.py example.png --mask-only --views demo_mask
~~~

Replace warm.png with an image of a large vehicle. Use adaptive for conditional computation. The graph3 diagnostic always searches for parts. A white-on-black silhouette can be submitted separately with --mask-only to estimate geometric hypotheses. A trace includes scores, ambiguity status, image dimensions and the selected rectangles as half-open pixel coordinates. Each node row contains the search score, relative center x and y, search window width and height and raw SVM margin. The rows represent the leading wheel, plate and second wheel candidates. Their coordinates are normalized to the proposed crop. Missing nodes indicate that the cascade skipped localization. Scores are uncalibrated.

The optional view export contains a normalized observation, a silhouette completion and projections at azimuth offsets of ±35°. Each pose mode includes two projected mirror points in resized-image pixels. UNRESOLVED indicates a poor or unavailable geometric fit. The trajectory command queries each available pose over time, with constant rates in azimuth degrees, elevation degrees and vehicle lengths per second. It returns mirror locations relative to the predicted silhouette box. These are hypothetical changes in viewpoint. A single still does not measure actual motion, metric distance or material properties.

## Architecture

1. The inherited V8 overview and object preview use low-resolution gradient and contrast responses. A frozen V6 foreground estimator supplies the vehicle crop. The inexpensive nine-window preview is retained. High-resolution sampling in V9 adaptive follows structural candidates.
2. Two linear HOG detectors search three body-normalized scales in a lower image band. A soft vertical prior ranks proposals. A horizontally separated second wheel is a hypothesis. No detector threshold certifies the presence of a part.
3. At the first refinement stage the vehicle-relative anchors are a wheel, the plate and a region above the plate. Optional refinement covers the region above the wheel, the second wheel and the space between the two wheel candidates. Each window spans roughly 40% of both crop dimensions. Collision handling may shift windows. Local specialists use 96 and 48 pixel samples. The relationship branch summarizes candidate confidence, offsets, scale ratios, relative distances and the position of the plate with respect to the wheel pair. Reflection preserves these features.
4. Adaptive stops at absolute margins of 3.0, 1.5 and 2.0. Fast lowers the first threshold to 1.5. Hybrid first spends three V8 grid windows and may then add three structural windows. A hybrid window may coincide with a grid window and receives its own specialist score. Parts3 and parts6 disable the relationship branch. Graph3 and graph6 include it. All diagnostic modes force their stated window counts.
5. Out-of-fold Bus and Van score quantiles define a possible overlap interval. Ambiguous cases may undergo a geometric fit check. A fit below 0.70 can yield an unresolved verdict. Geometric review never overrides a forced first choice. The low-level spatial signals use no Bus or Van label at inference. Part names and supervision are explicit in this experimental layer.
6. A separate mirror model uses Fourier terms through order 12 of signed azimuth, interacted with body length and width relative to height, elevation and inverse distance ratio. Ridge regression predicts mirror position and a visibility score. Both sides share coefficients through reflection. The response is periodic and continuous in azimuth. Inverse mode selection and visibility changes can be discontinuous. The offline viewer displays rasterized test cases with measured errors and can filter for failures. No mirror points enter the photo classification scores.

## Reproduction

Run these steps in a copy if preserving the supplied measurements. The procedures overwrite generated artifacts. restore.py downloads or verifies 1,300 pinned inputs. Numeric libraries, image codecs and CPU scheduling can affect exact reproducibility.

~~~bash
python restore.py
python train_local.py
python fit8.py
python calibrate8.py
python fit_detectors.py
python fit9.py
python mirrors.py
python hidden.py
python bench9.py
python bench9.py --replication
python metrics.py
python report.py
python dashboard.py
python -m unittest -v
~~~

The first three fitting commands after restoration are optional when reusing the included V8 weights, heads and fold scores. The V6 segmenter and silhouette inverse are frozen prerequisites included here. The original 600 training photos include 400 used by the segmenter. The detectors are cross-fitted over five folds before the local specialists are trained. Training-fold signals calibrate the combination heads and overlap margins. These are stacking and tuning estimates, without fully nested validation. The evaluation groups never enter fitting. The archive includes part annotations so the upstream multi-gigabyte CSVs are unnecessary. The source selection utility fresh.py requires the earlier V6 exclusion manifest only to reconstruct the replication selection from scratch. replication.json is sufficient for exact image restoration.

The report template contains interpretation of the recorded run. report.py replaces the numerical comparison tables. Update the narrative and viewer counts before using them for a different run. The regression tests intentionally check the released measurements. Optional check_ui.py uses Playwright and a local Chromium executable at /usr/bin/chromium.

## Data and boundaries

- The original manifest contains 600 training images and 500 previously evaluated photographs, split into 300 original test images, 100 validation images and 100 V8 extension images. The replication manifest was drawn from unused Open Images training segmentation records with IDs beginning with 0, 1 or 2. We excluded IDs and JPEG digests from earlier V6 and V8 manifests. We selected the first 100 available examples per category in deterministic SHA-256 order after filtering images with conflicting categories or target box area below 20%. Training and replication are disjoint even though both originate from the upstream training split.
- [Open Images V5](https://storage.googleapis.com/openimages/web/download_v5.html) and [training bounding boxes](https://storage.googleapis.com/openimages/2018_04/train/train-annotations-bbox.csv) are from Google and contributors. Annotation data are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Photo licenses and attributions follow the original sources. Only selected IDs, hashes, derived measurements and filtered annotations are included. Original photographs are excluded.
- annotations.py extracts the selected boxes, merges Wheel with Tire and associates locations with the largest labeled vehicle. The train and replication sources are the April 2018 train bounding boxes. The previous cohort uses Open Images test and validation bounding boxes. The filtered and associated records are train_parts.json, replication_parts.json and eval_parts.json. Only train_parts.json is consumed during fitting.
- The procedural meshes are generated locally by fleet.py. The image-level metrics do not show whether the inferred object is the same physical instance across views. Real-world mirror shape, physical properties and hidden surfaces have no ground-truth verification here.

## Files for audit

The results directory contains two JSONL traces with one record for each method and photo, environment metadata and hashes, point-level results, paired tests and a summary CSV. The mirrors and hidden CSVs include both sides of every synthetic view. The known-condition control uses privileged parameters. The best-candidate control uses ground truth after prediction. The top inverse mode is the available prediction from the supplied silhouette.
