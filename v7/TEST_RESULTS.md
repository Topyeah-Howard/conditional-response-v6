# V7 adaptive vehicle recognition

V7 reads image gradients inside the estimated vehicle region and across the full frame. Both versions retain the V6 vehicle segmenter. The largest observed gain comes from using the RGB image beyond the initial mask. The 3D branch checks the fit of ambiguous cases and exposes candidate views. It did not improve forced classification here.

Each split contains equal numbers of Bus and Van. The 200-image head uses the previous classification training set. The 600-image head adds 400 labeled images already used to train the frozen segmenter. The 100-image validation set comes from a separate Open Images split with distinct IDs and digests. No images from either evaluation set are used for fitting or routing.

## Previous test set (300 photos)

| Pipeline | Hits | Accuracy | Bus recall | Van recall | Mean ms | P95 ms | CPU ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| V6 vehicle | 186 | 62.00% | 73.3% | 50.7% | 7.69 | 9.74 | 7.67 |
| Refitted mask only | 190 | 63.33% | 72.0% | 54.7% | 7.76 | 9.94 | 7.75 |
| V7 adaptive (200) | 235 | 78.33% | 80.7% | 76.0% | 17.56 | 24.95 | 17.55 |
| V7 all stages (600) | 247 | 82.33% | 80.0% | 84.7% | 21.78 | 26.71 | 21.76 |
| V7 adaptive 2D (600) | 246 | 82.00% | 79.3% | 84.7% | 15.09 | 23.98 | 15.07 |
| V7 adaptive + review (600) | 246 | 82.00% | 79.3% | 84.7% | 15.73 | 25.28 | 15.71 |

Compared with V6, the 600-image adaptive model corrected 87 predictions and introduced 27 errors. The paired exact McNemar p-value is 1.53e-08. Its Wilson 95% accuracy interval is 77.3% to 85.9%.

The model returned one label on 210/300 photos (183 correct), accepted both labels on 52 and left 38 unresolved. The table scores a forced first choice on every photo, including ambiguous cases.

Geometric review ran on 108 photos. Forcing the geometry-augmented score on those cases yielded 246 correct predictions overall. No automatic label override was enabled. Exit counts by S were 4 (109 images), 8 (32 images), 24 (29 images), 32 (130 images).

## Fresh validation set (100 photos)

| Pipeline | Hits | Accuracy | Bus recall | Van recall | Mean ms | P95 ms | CPU ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| V6 vehicle | 65 | 65.00% | 74.0% | 56.0% | 7.64 | 8.93 | 7.63 |
| Refitted mask only | 74 | 74.00% | 80.0% | 68.0% | 7.80 | 10.54 | 7.78 |
| V7 adaptive (200) | 78 | 78.00% | 88.0% | 68.0% | 17.29 | 26.16 | 17.26 |
| V7 all stages (600) | 83 | 83.00% | 88.0% | 78.0% | 21.25 | 25.51 | 21.22 |
| V7 adaptive 2D (600) | 83 | 83.00% | 88.0% | 78.0% | 14.28 | 22.06 | 14.25 |
| V7 adaptive + review (600) | 83 | 83.00% | 88.0% | 78.0% | 14.47 | 23.95 | 14.45 |

Compared with V6, the 600-image adaptive model corrected 28 predictions and introduced 10 errors. The paired exact McNemar p-value is 0.0051. Its Wilson 95% accuracy interval is 74.5% to 89.1%.

The model returned one label on 75/100 photos (63 correct), accepted both labels on 17 and left 8 unresolved. The table scores a forced first choice on every photo, including ambiguous cases.

Geometric review ran on 32 photos. Forcing the geometry-augmented score on those cases yielded 83 correct predictions overall. No automatic label override was enabled. Exit counts by S were 4 (38 images), 8 (13 images), 24 (13 images), 32 (36 images).

## Isolated scale sweep

Each numeric setting adds one local image grid to the silhouette descriptor. Increasing S raises spatial resolution. The multi-stage policy combines several settings. The sweep uses the 600-image fit. Each timing includes a fresh segmentation.

| Level | Test accuracy | Test ms | Validation accuracy | Validation ms |
|---|---:|---:|---:|---:|
| coarse | 57.00% | 7.28 | 55.00% | 7.12 |
| shape | 63.33% | 7.53 | 74.00% | 7.45 |
| s_4 | 74.00% | 8.56 | 75.00% | 8.47 |
| s_6 | 76.33% | 8.92 | 72.00% | 8.66 |
| s_8 | 78.67% | 8.87 | 84.00% | 9.05 |
| s_12 | 78.00% | 9.54 | 77.00% | 9.46 |
| s_16 | 77.67% | 10.04 | 80.00% | 9.85 |
| s_24 | 78.33% | 12.22 | 79.00% | 11.91 |
| s_32 | 78.67% | 15.41 | 77.00% | 14.68 |

The observed grid is discrete. The best scale can change across samples. These data do not establish a universal threshold or prove that excessive precision always causes within-class fragmentation.

## Simulation only

The inverse model takes silhouettes of 30 held-out simulated vehicle bodies from 300 viewpoints. It predicts candidate shapes and angles, then projects the best hypothesis at two unseen azimuths (±35°). Masks are centered and normalized before scoring.

| Input | Mean absolute yaw error | Mean novel-view IoU | Mean projections |
|---|---:|---:|---:|
| full | 3.16° | 87.60% | 2.15 |
| partial | 4.59° | 87.34% | 2.27 |

Real photographs have no pose or hidden-view ground truth in this experiment. The simulated IoU does not measure real-world reconstruction fidelity.

## Measurement protocol

Intel Xeon Platinum 8573C, Linux, Python 3.12, one logical CPU, batch size one. The methods run in randomized order on each decoded image after warm-up. Wall time includes segmentation, feature extraction, conditional review and decision. It excludes I/O, decoding, initialization and compilation. One timing per image, subject to shared-host variation. CPU time measures execution time, not energy. The isolated grid was timed separately.

The original test set has been examined in prior work. The new 100 images provide a second check within the same dataset. Near duplicates, collection biases and contextual cues in the full frame remain possible. See [the method](README.md) and [machine-readable results](results/metrics.csv).
