# V9 | Do structural regions help recognize a vehicle?

> **Historical correction from V11.** Some indicators remained visible in the original missing-mirror experiment. With the entire assembly removed, the replay scored 378 of 629 targets (60.10%). The original figures below are retained for reproducibility. See the [correction and protocol](../v11/TEST_RESULTS.md#correction-to-the-previous-mirror-removal-experiment) and [replay data](../v11/results/legacy_audit.csv).

**Keep V8 as the classification baseline.** V9 identified wheel locations more often than a fixed point. Its structural regions and explicit relationships did not improve Bus versus Van recognition in this study. Mirror location prediction worked on simulated bodies, including a more difficult experiment with both mirrors removed. No real mirror localization label was available.

## Previously unused photographs

The replication cohort has 100 Bus and 100 Van photos. Model parameters were frozen before selecting this group. These images came from an unused portion of the Open Images training split. They were held out from this project's training. This is a project-specific test, separate from the official benchmark.

| Method | Hits | Accuracy | Bus recall | Van recall | Mean ms | P95 ms | CPU ms | Windows |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| V8 rank3 | 163 | 81.5% | 81.0% | 82.0% | 14.13 | 21.38 | 14.10 | 3.00 |
| V9 parts3 | 158 | 79.0% | 76.0% | 82.0% | 19.47 | 31.52 | 19.46 | 3.00 |
| V9 graph3 | 157 | 78.5% | 76.0% | 81.0% | 19.30 | 29.17 | 19.26 | 3.00 |
| V8 rank6 | 165 | 82.5% | 80.0% | 85.0% | 17.27 | 27.55 | 17.23 | 6.00 |
| V9 parts6 | 164 | 82.0% | 80.0% | 84.0% | 22.51 | 37.27 | 22.47 | 6.00 |
| V9 graph6 | 163 | 81.5% | 80.0% | 83.0% | 22.02 | 32.96 | 22.01 | 6.00 |
| V8 all | 165 | 82.5% | 81.0% | 84.0% | 19.47 | 25.98 | 19.44 | 9.00 |
| V8 adaptive | 164 | 82.0% | 79.0% | 85.0% | 14.17 | 22.87 | 14.14 | 2.91 |
| V9 adaptive | 163 | 81.5% | 80.0% | 83.0% | 16.51 | 28.72 | 16.49 | 2.77 |
| V9 hybrid | 163 | 81.5% | 80.0% | 83.0% | 16.21 | 29.53 | 16.19 | 2.91 |
| V8 fast | 164 | 82.0% | 80.0% | 84.0% | 10.15 | 22.44 | 10.14 | 2.52 |
| V9 fast | 162 | 81.0% | 80.0% | 82.0% | 12.31 | 27.93 | 12.30 | 2.38 |

- V9 adaptive corrected five V8 errors and introduced six. The difference is −0.5 percentage points. The exact paired two-sided test gives p = 1.00. The Wilson 95% intervals for accuracy are 76.1–86.7% for V8 and 75.5–86.3% for V9. These data cannot establish equivalence or a reliable advantage.
- V9 adaptive averaged 2.35 ms more per image (+16.6%) despite using fewer detail windows. It ran the locator on 101 of 200 images. With three windows throughout, V9 graph took 19.30 ms and V8 rank took 14.13 ms. At a similar measured time, V8 all nine reached 82.5% in 19.47 ms. The equal-window comparison does not equalize CPU time.
- With three structural windows, adding the relationship branch changed 158 correct to 157. With six it changed 164 to 163. These controls share exactly the same selected pixels and local scores. Each combination head was fitted separately. The branch includes both part-level confidence and relative geometry. This comparison does not isolate the pairwise terms alone.
- V9 adaptive issued 14 overlap and 11 unresolved verdicts. Its 175 single-label decisions were 85.7% accurate at 87.5% coverage. V8 had 174 single-label decisions with 86.2% accuracy. The main table always counts every top choice, including ambiguous cases. The empirical margin interval is a decision aid. It does not estimate the critical precision interval S.

## Previously examined photographs

These 500 photographs were used to evaluate earlier versions. They are useful for regression checks and are reported separately from the replication cohort.

| Method | Hits | Accuracy | Bus recall | Van recall | Mean ms | P95 ms | CPU ms | Windows |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| V8 rank3 | 415 | 83.0% | 81.2% | 84.8% | 14.07 | 20.21 | 13.99 | 3.00 |
| V9 parts3 | 404 | 80.8% | 79.6% | 82.0% | 19.22 | 27.93 | 19.17 | 3.00 |
| V9 graph3 | 402 | 80.4% | 78.4% | 82.4% | 19.14 | 27.50 | 18.95 | 3.00 |
| V8 rank6 | 421 | 84.2% | 83.6% | 84.8% | 17.11 | 25.98 | 17.04 | 6.00 |
| V9 parts6 | 410 | 82.0% | 80.4% | 83.6% | 22.11 | 30.72 | 22.04 | 6.00 |
| V9 graph6 | 411 | 82.2% | 80.8% | 83.6% | 22.23 | 33.09 | 22.07 | 6.00 |
| V8 all | 422 | 84.4% | 84.0% | 84.8% | 20.21 | 29.68 | 20.09 | 9.00 |
| V8 adaptive | 421 | 84.2% | 83.6% | 84.8% | 13.55 | 21.42 | 13.54 | 2.80 |
| V9 adaptive | 410 | 82.0% | 80.4% | 83.6% | 16.11 | 27.84 | 16.05 | 2.84 |
| V9 hybrid | 411 | 82.2% | 80.4% | 84.0% | 16.15 | 29.99 | 16.11 | 2.80 |
| V8 fast | 417 | 83.4% | 82.4% | 84.4% | 10.23 | 21.46 | 10.21 | 2.45 |
| V9 fast | 409 | 81.8% | 80.0% | 83.6% | 12.35 | 27.80 | 12.34 | 2.50 |

V9 adaptive corrected 13 V8 errors and introduced 24 (paired p = 0.099). V9 scored 248/300 on the original set, 82/100 on the earlier validation group and 80/100 on the V8 extension. V8 scored 257/300, 84/100 and 80/100. The V9 hybrid retains V8 ranking for its first three windows and adds structural evidence only for difficult cases. Hybrid also fell short in both cohorts.

## Can the image signal find parts?

The location check runs the locator on every image using the three-window diagnostic mode. The reference box is never supplied to inference. A hit means the highest-ranked point lands inside any associated reference rectangle of that part. A fixed point per part was selected to maximize training hits on a 2.5% grid within the same proposed vehicle crop. Its normalized coordinates were (0.625, 0.875) for wheels and (0.425, 0.800) for plates.

| Group | Candidate | Annotated images | Fixed | V9 | V9 hit rate | Paired p |
|---|---|---:|---:|---:|---:|---:|
| Replication | Wheel or tire | 44 | 12 | 26 | 59.1% | 0.0043 |
| Replication | Registration plate | 16 | 2 | 4 | 25.0% | 0.688 |
| Previous | Wheel or tire | 218 | 35 | 160 | 73.4% | <0.001 |
| Previous | Registration plate | 75 | 4 | 15 | 20.0% | 0.0074 |

The training association step found 161 photographs with wheel or tire labels and 29 with plate labels. Predicted crop filtering and minimum size checks further reduce usable positives. Only 17 plate boxes and 358 wheel or tire boxes provided positive training patches before jitter. A candidate can exist when the true part is hidden. The detector always returns a best location, even if weak. The low plate hit rates make plate-dependent regions a plausible failure source. This experiment does not prove that attribution.

Open Images does not link every part to a particular vehicle. For evaluation, we select the largest box for the target category, retain parts whose centers lie inside it and whose area is below 18% of its area, and merge overlaps above IoU 0.55 within each type. Group, depiction and inside flags are excluded. Visibility and truncation can vary. Missing labels, nearby objects and multiple wheels make this a positive-subset pointing score. It cannot measure detection precision, recall on all photographs or semantic part identity across frames.

## Predicting missing mirror positions

A separate continuous response model was trained on 36 procedural vehicles with 32 viewpoints each. Testing used 18 different bodies, six each of urban buses, vans and coaches, with 24 viewpoints per body. Each view contributes two possible mirror sides. Of 864 side-view pairs, 629 showed at least six mirror or support pixels in the original 224 × 224 rendering. The target is the visible pixel centroid. For each axis divide the pixel displacement by the corresponding dimension of the complete silhouette box, then compute the Euclidean norm. We report two tolerances. A value of 0.10 corresponds to one tenth of the width for a purely horizontal error.

| Input or control | Median error | Mean error | Hits ≤ 0.05 | Hits ≤ 0.10 | Rate ≤ 0.10 |
|---|---:|---:|---:|---:|---:|
| Fixed point optimized on training views | 0.322 | 0.453 | 69 | 166 | 26.4% |
| Known camera conditions and body ratios | 0.039 | 0.043 | 411 | 601 | 95.5% |
| Complete silhouette, top inferred pose | 0.041 | 0.054 | 373 | 552 | 87.8% |
| Both assemblies removed, top inferred pose | 0.061 | 0.173 | 273 | 438 | 69.6% |
| Complete silhouette, best candidate selected with truth | 0.034 | 0.045 | 428 | 574 | 91.3% |

The last row is an oracle diagnostic per point. A deployable system cannot select that candidate with ground truth. The known-condition row also has privileged inputs. The fixed baseline maximizes the 0.10 hit rate on a grid with 0.02 spacing. Counts share bodies and views and should not be treated as 629 independent vehicles.

For the removal experiment, both mirror assemblies are deleted from the face list before rasterization. Framing and the camera stay fixed. The inverse sees only the remaining binary silhouette and uses its own crop. The complete box is used to express scoring errors after inference. The gap between median and mean errors reflects some large misses. Cases where the mirrors are originally invisible do not contribute to the position score. The result covers projected points under a shared simulator, not a restoration of mirror shape, image texture or real hidden geometry. The mirror prior does not vote in the photograph classifier.

## Measurement and reproducibility

Measurements use an Intel Xeon Platinum 8573C, one pinned logical CPU, one software thread per library, no GPU and one image per call. All 12 pipelines were warmed three times and executed independently in randomized order for each image. The timer starts from decoded RGB at up to 512 pixels on the long side. It includes requested segmentation, part search, refinement and automatic geometric review. Downloads, image decoding, model initialization, optional visualization and first compilation are excluded. CPU ms measures process time. We did not measure power, energy, FLOPs or training compute. Wall time is sensitive to machine load. The paired values use two-sided exact binomial tests of discordant predictions with no adjustment for multiple exploratory comparisons.

All photos retain backgrounds. Each cohort is balanced and targets large vehicles with a labeled box covering at least 20% of the frame. Exclusions check IDs and source hashes. Processed PNG hashes are also unique across the 1,300 project photos. Near duplicates, scene context and label ambiguity remain possible. These tests cover a two-class problem. They do not evaluate general object recognition, metric depth, arbitrary occlusion or physical material properties. This experiment compares V8 and V9 only. No external foundation model was run on the new cohort.

The archive contains the offline viewer, raw predictions, timing traces, per-image point checks, paired tests and frozen model hashes. See README.md for commands, data provenance and license links.
