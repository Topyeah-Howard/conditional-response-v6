# V14 evaluation · Which pixels belong together?

**Supported claim.** On static textured panels, previous observations let a single new image recover much of a spatial partition. The verified method reached 85.26% matched IoU with 74.11% pixel coverage. It returned a high fraction of correct positive links, yet missed over half the true same-panel pairs. These measures describe different aspects of the partition.

**Scope.** All data are simulations. A query sees the same scene from a different viewpoint with unchanged camera intrinsics. This test does not establish general object segmentation from one unfamiliar photograph. No natural-image model, semantic classifier, object vocabulary or active re-observation policy was evaluated.

## Protocol

We used 18 seeds from 31000 through 31017 across six conditions, for 108 recordings with 3–5 visible planes or panels including the background. Conditions share seeds and are correlated. Each recording has eight 320 × 224 RGB observations at irregular times over 0.71 s and a synchronized 200 Hz camera motion stream. The mapping target is frame zero. A separate path generates one unlabelled RGB query at 0.94 s. The estimator receives no query pose or query motion. Each recording builds a fresh map. Panel labels only enter scoring. The program uses deterministic geometry, correspondence tests and heuristics. No weights were fitted on these 108 trials.

The following percentages average per-image values, including unassigned pixels in the denominators where applicable. Time is mean CPU wall latency in milliseconds for one recording or query. Dashes mark shared operations without independent timing.

| Input | Method | Matched IoU | Coverage | Pair precision | Pair recall | Pair F1 | ms |
|---|---|---:|---:|---:|---:|---:|---:|
| reference | cold | 21.63 | 100.00 | 59.18 | 72.28 | 62.01 | 62.52 |
| reference | sparse | 57.54 | 100.00 | 86.79 | 64.51 | 73.58 | — |
| reference | raw | 69.17 | 80.36 | 97.46 | 59.16 | 73.18 | — |
| reference | layer | 80.70 | 88.45 | 95.87 | 70.42 | 81.05 | — |
| reference | region | 86.13 | 88.34 | 96.80 | 70.35 | 81.31 | 160.41 |
| query | cold | 26.88 | 100.00 | 64.73 | 74.61 | 67.04 | 58.09 |
| query | reuse | 32.04 | 88.34 | 69.92 | 47.92 | 56.64 | — |
| query | global_warp | 71.73 | 79.99 | 90.41 | 46.88 | 61.48 | 48.16 |
| query | projected | 84.69 | 74.84 | 98.47 | 45.46 | 61.82 | — |
| query | verified | 85.26 | 74.11 | 99.22 | 45.31 | 61.81 | 58.29 |
| query | forced | 90.58 | 100.00 | 97.91 | 93.53 | 95.60 | 61.87 |

The cold baseline uses Felzenszwalb graph segmentation. Sparse assigns the nearest accepted plane. Raw tests photometric support, layer regularizes plane IDs, and region separates local islands. Reuse copies the old regions at the same coordinates. Global warp fits one image homography. Projected uses separate plane warps with depth ordering. Verified also checks local appearance. Forced extends verified labels over gaps. All map-based methods benefit from prior views. The global warp serves as the stronger map-based comparison for matched IoU.

The mapping pipeline took 160.4 ms on average plus 32.3 ms for descriptors and map preparation. Verified query latency had a 57.2 ms median and 65.0 ms 95th percentile. Timers exclude rendering, file I/O, scoring and viewer generation. Runs used one OpenCV thread and single-thread BLAS settings with a separate warm-up. Timings depend on host load. No hardware energy or FLOP measurement was made. An independent repeat of the main run reproduced all original quality fields on 1,188 rows. Timing varied.

## Where the grouping changes

| Condition | Reference plane IoU | Reference region IoU | Query cold IoU | Query verified IoU | Query forced IoU |
|---|---:|---:|---:|---:|---:|
| normal | 87.56 | 88.78 | 16.75 | 85.24 | 92.04 |
| islands | 87.75 | 86.69 | 20.31 | 86.78 | 90.62 |
| colour | 84.61 | 85.46 | 65.70 | 85.95 | 89.48 |
| coplanar | 55.19 | 86.47 | 19.80 | 86.38 | 88.33 |
| hidden_edge | 83.87 | 84.98 | 20.80 | 83.67 | 92.09 |
| twin | 85.19 | 84.37 | 17.90 | 83.54 | 90.94 |

Two separate coplanar panels share one motion response. Splitting support into islands raised reference IoU from 55.2% to 86.5% for this condition. The same rule slightly reduced IoU on islands at distinct depths. A single object split by an occluder can fragment. The border rule helps a wide background in this simulator and can be wrong on real scenes.

**Identical input control.** For each of 18 seeds, hidden_edge and twin have byte-identical first images and different underlying partitions. Their ground-truth partitions agree at only 59.84% mean pair F1. The deterministic appearance method gives the same partition on both members of each pair. No deterministic method given only that image and the same prior state can return both correct partitions. Subsequent observations differ under camera translation. This construction establishes ambiguity for these images. It gives no general bound on natural photographs.

## Rejection and new content

* All 108 familiar queries registered. None of 108 separately generated scenes registered against the wrong map. This small control does not cover visually similar real-world locations.
* We inserted a new textured 90 × 92 patch at a random location per query. All 108 queries still registered. Before the appearance check, 90.10% of patch pixels inherited old region IDs. Verification reduced that fraction to 0.21%. Outside the patch, coverage changed from 72.17% to 71.76%.
* In a secondary exploratory test, connected disagreements located the new patch with 85.80% mean best-candidate IoU. The union of proposed changes had 95.54% mean precision and 89.60% mean recall. On unchanged views, 48 of 108 produced at least one false candidate. Those regions averaged 0.27% of the image over all unchanged views. Treat them as locations to revisit.
* The forced method assigned **100% of the inserted patch to old IDs**. It works well when gaps really continue existing panels and cannot represent new entities. Keep its predictions separate from supported membership.

## Reading the scores

For every unordered pixel pair, the positive relation means both pixels have the same valid ID. Count correct positive pairs by summing n(n−1)/2 over cells of the truth-by-prediction contingency table. Divide by all predicted positives for precision and by all same-panel pairs in the reference partition for recall. F1 is their harmonic mean per image. Large panels dominate pair counts.

For verified queries, 45.31% of true same-panel pairs were recovered, 0.87% had two assigned pixels in different groups and 53.81% had at least one unknown pixel. Rounding affects the sum. The 99.22% precision applies only to predicted positive pairs. **Verified pair F1 (61.81%) trailed the appearance baseline (67.04%)** despite higher matched IoU. An application requiring every pair to be resolved should account for that shortfall.

Matched IoU uses a one-to-one assignment maximizing summed intersection over union, divided by the larger of the true and predicted group counts. Unmatched groups contribute zero. Background counts as one panel. Unknown pixels reduce the overlap of their true groups. Coverage counts assigned pixels. Pixel match in the CSV uses the same IoU-optimal alignment. None of these is a semantic recognition score.

[Summary](results/summary.csv) · [Case means](results/by_case.csv) · [Observations](results/observations.csv) · [Registration and rejection](results/controls.csv) · [New regions](results/changes.csv) · [Identical inputs](results/twins.csv) · [Environment](results/environment.json)
