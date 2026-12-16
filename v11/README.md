# Conditional response perception V11

V11 predicts a vehicle category and can project the likely position, size and visibility of two mirror assemblies. The default input is one RGB photograph. No camera calibration, timestamp or user-supplied part annotation is needed. A second input mode accepts a white-on-black silhouette.

[Experiment report](TEST_RESULTS.md) · [Interactive viewer](comparison.html) · [Legacy correction](results/legacy_audit.csv) · [Photo comparison](results/summary.csv) · [Projection with reference masks](results/geometry_summary.csv) · [Automatic foreground](results/deployment_summary.csv)

**Correction.** Earlier synthetic removal by material left indicator lights attached to a subset of vehicles. V11 tags the entire mirror assembly at construction. The report includes corrected results for the original V9 and V10 tests. Those two old model files are retained unchanged for comparisons.

## Quick start

Open comparison.html directly to inspect 576 views without installing packages. The viewer includes the estimated extent, reference centroid and optional wheel and upper-band markers. The simulations in the viewer use reference silhouettes. See the RGB-only tables before interpreting these results.

Run the following from the extracted directory with Python 3.12.

~~~bash
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
python -m unittest -v
python predict.py warm.png --views demo
python predict.py example.png --mask-only --views demo_mask
python trajectory.py demo/trace.json --times 0 0.25 0.5 1 --rates 25 1 0.1
~~~

Use a prominent single vehicle for classification. The small images exercise the interface. Optional exports include a trace, normalized silhouettes, the inferred foreground for RGB, and an overlay. Crop outlines are blue at S = 6, amber at 12 and green at 18. Pink points mark predicted centroids. An outline centered there displays the expected width and height if available. Coordinates are in the processed image, whose long side is at most 512 pixels. Classification windows use half-open bounds.

The trace separates the forced top choice from a verdict that can also be overlap or unresolved. Each stage has a signed Bus versus Van margin. Positive values favor Van. The agreement record is present only if relationship processing ran. Top-level geometry describes an optional classification review. The view_geometry block describes the inherited body shape projection. The projection block records mirror hypotheses, the crop frame and relative weights. These are uncalibrated. Visibility refers to the counterfactual intact assembly. Predicted size describes projected visible pixels including the support arm. The system cannot measure real hidden geometry or material properties from a still.

## Architecture

- **Photo classification.** A cheap whole-image comparison precedes a foreground crop, two body bands and the vehicle ends. Plain adds high-resolution samples on uncertain images. Cues adds a contour profile, two wheel proposals and upper-band darkness and gradient statistics. Relations adds explicit offsets, relative scales, cross-part differences and agreement with an outline-only forecast. Adaptive uses that evidence to decide whether to raise the upper band and end regions to S = 18. S is the number of gradient cells per side of a crop. The initial absolute margin gates are 2.0 and 1.6. The final threshold is 0.85 + 0.8 × (1 − agreement) × cue strength. A larger threshold requests more review.
- **Projection.** Three 80-tree regressors share training views, tree settings and target definitions. Their inputs are the silhouette alone, the silhouette plus local RGB responses, and those measurements plus explicit spatial relationships. Votes are grouped by projected front direction. Each group predicts pose, mirror coordinates, size and visibility together with approximate wheel and glazing extents. A continuous Fourier prior accounts for 20% of each point estimate when visible votes exist. The prior is inherited from V10. Absent visible votes, it provides a fallback with unknown size. The optional fused projector mixes the relationship and frozen V10 predictions within each mode. It is retained for comparison.
- **Automatic foreground.** The optional RGB projection route tests a linear color plane fitted to a narrow border. It accepts only low residuals, a plausible foreground fraction, minimal border contact and a sufficiently large component set. Otherwise it uses the pretrained segmenter. This choice does not modify the category score. No background assumptions are guaranteed for natural photographs.
- **Time queries.** The trajectory utility uses the estimated pose modes. Rates are azimuth degrees per second, elevation degrees per second and vehicle lengths per second. The initial correction to the Fourier response decays with pose displacement. The prediction stays anchored at time zero. These are hypothetical camera trajectories. No motion was observed and temporal accuracy has not been measured.

Select a recognition policy with --mode adaptive, plain, cues or relations. Use --projector relations, outline, cues or fused with --views for the optional RGB projection. The default is relations. Silhouette-only input uses outline. The upper-band center is a visual proxy. Wheel proposals and band statistics are not ground-truth part labels.

## Reproduction

Weights and reference measurements are included. Results can be audited with results11.py, audit11.py, report.py and the unit tests without downloading photographs. Use a separate copy when rebuilding because commands replace measurement files and model weights. The project relies on frozen models and cross-fitted training outputs inherited from V9 and V10. The segmentation model was trained on some of the original 600 training images. All newly evaluated photographs were excluded from fitting.

~~~bash
python restore.py
python render11.py
python fit_geometry.py
python fit_photo.py
python bench11.py
python compare_geometry.py
python legacy_audit.py
python rgb_control.py
python challenge.py
python deployment.py
python results11.py
python audit11.py
python report.py
python dashboard.py
python -m unittest -v
~~~

The two old comparison models and the Fourier prior are frozen. The V11 forests use complete and cleanly removed assemblies. Training face tags supervise the target and never enter the RGB-only inference API. The binary reference mask is explicitly supplied in compare_geometry.py. The misalignment experiment deliberately reflects the color image. In deployment.py the reference mask is used only in the reference branch and when measuring errors. The primary inputs contain 24 test bodies and the extra foreground challenge contains 18 more. The two sets are disjoint from the 54 training meshes. The shape family is shared.

Numeric tables are rebuilt from measured records. The report interpretation describes the archived runs. Review narrative text when changing data or methods. The optional browser test check_ui.py requires Playwright and Chromium at /usr/bin/chromium. Timing, image encoders and floating-point reductions may vary by platform.

## Data and audit files

[Open Images](https://storage.googleapis.com/openimages/web/download_v5.html) labels and annotations are by Google and contributors under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The archive contains IDs, hashes, derived measurements and synthetic renderings. Original photos retain their individual licenses and are excluded. restore.py verifies 2,100 image records. The old manifest covers training and prior tests. replication.json and unseen.json record the earlier project cohorts. new11.json contains the 400 new photographs. Selection used previously unused segmentation records from upstream train IDs outside prefixes 0, 1 and 2, with no competing target category and at least 20% target area. The SHA-256 order is deterministic. fresh.py records the selection rule with the earlier V6 exclusion list. The frozen manifests suffice for restoration.

The results directory contains image-level JSONL traces, geometry point records, foreground audits, exact paired comparisons, bootstrap intervals and model hashes. The files with the name challenge describe the optional fusion variant. The deployment files describe the default relationship projector. The legacy replay retains the original scoring targets solely for comparability. The old material rule is deliberately isolated in legacy_audit.py.
