# V10 | Part-specific precision and missing mirror projection

> **Historical correction from V11.** Some indicators remained visible in the original missing-mirror experiment. With the entire assembly removed, the replay scored 642 of 842 targets (76.25%). The original figures below are retained for reproducibility. See the [correction and protocol](../v11/TEST_RESULTS.md#correction-to-the-previous-mirror-removal-experiment) and [replay data](../v11/results/legacy_audit.csv).

**The clearest gain was in synthetic completion.** Given only a silhouette with both mirror assemblies removed, V10 placed 787 of 842 eligible points within tolerance, compared with 589 for V9. In the separate real-photo task, V9 adaptive had a slightly higher first-choice accuracy and lower latency than V10 adaptive on the new cohort. Retain V9 as a practical photo baseline. V10 provides an experimental part-level trace and a stronger completion model under the tested rendering conditions.

## 1. New photographs

The 400 previously unused Open Images photographs contain 200 Bus and 200 Van examples. The main benchmark kept every image in the denominator. The decision requires one first choice, even when the separate verdict reports ambiguity.

| Method | Hits | Accuracy | Bus recall | Van recall | Mean ms | P95 ms | CPU ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| V8 adaptive | 326/400 | 81.50% | 82.00% | 81.00% | 12.22 | 18.36 | 12.16 |
| V8 fast | 325/400 | 81.25% | 82.00% | 80.50% | 9.00 | 18.73 | 8.95 |
| V9 adaptive | 343/400 | 85.75% | 85.50% | 86.00% | 14.24 | 23.50 | 14.21 |
| V10 adaptive | 341/400 | 85.25% | 86.50% | 84.00% | 17.87 | 30.68 | 17.82 |
| V10 body | 344/400 | 86.00% | 87.50% | 84.50% | 23.15 | 27.88 | 23.02 |
| V10 fast | 341/400 | 85.25% | 86.50% | 84.00% | 17.10 | 32.05 | 17.02 |
| V10 mixed | 341/400 | 85.25% | 86.50% | 84.00% | 29.19 | 36.47 | 29.10 |
| V10 s12 | 340/400 | 85.00% | 83.00% | 87.00% | 24.18 | 28.31 | 24.13 |
| V10 s18 | 341/400 | 85.25% | 86.00% | 84.50% | 29.82 | 35.84 | 29.73 |
| V10 s6 | 336/400 | 84.00% | 83.00% | 85.00% | 20.78 | 26.14 | 20.59 |
| V10 ungated | 336/400 | 84.00% | 83.50% | 84.50% | 29.90 | 35.73 | 29.86 |

- Relative to V8 adaptive, V10 adaptive corrected 23 mistakes and introduced 8, a 3.75 percentage point increase (paired p = 0.0107). Relative to V9 it corrected 12 and introduced 14, a 0.50 point decrease (p = 0.845). Wilson 95% intervals span 81.44–88.39% for V10 and 81.98–88.84% for V9. These results offer no evidence of a reliable advantage over V9. Multiple comparisons were exploratory.
- Fixed S = 6, 12 and 18 produced 336, 340 and 341 correct. Increasing S did not show a clear reversal in aggregate accuracy over these three scales. The mixed policy and fixed S = 18 disagreed on 22 photos, with 11 wins in each direction. A shared total can conceal different mistakes.
- Mixed uses part-specific scale choices and evidence thresholds throughout. Ungated keeps weak locations. Mixed corrected 9 and lost 4 relative to ungated (p = 0.267). The body-only diagnostic reached 344/400. Adding the final wheel and mirror stage to it corrected 3 and lost 6 (p = 0.508). These heads were fitted separately. The small differences do not establish a causal effect of any individual part.
- V10 adaptive reduced mean latency by 40.1% compared with fixed S = 18 and obtained the same number correct. It used 25.5% more wall time than V9 adaptive. The foreground stage was skipped 120 times. Just 54 photographs reached the small-part search. The quality gate accepted 36 wheel regions and 23 projected mirror regions. These counts measure processing decisions. No real mirror annotations were available for localization scoring.
- The V10 adaptive verdict classified 357 images unambiguously, of which 88.80% were correct. Another 23 had overlapping labels and 20 were unresolved. The ambiguity thresholds are empirical score quantiles and differ from the precision choices below.

## 2. What the training folds say about S

S is the number of gradient cells across each side of a sampled patch. A higher value requests more pixels and finer spatial features. It cannot recover information absent in the input. For each role we retained tested scales whose mean training-fold log loss was within one paired standard error of the best scale. Each row uses predictions for the corresponding part alone. The two end regions share coefficients.

| Region | Accepted values | Interpretation |
|---|---|---|
| Body | 12, 18 | Similar loss at both scales |
| Upper glazing band | 12, 18 | Fine sampling when source pixels permit |
| Lower band | 12 | Mean loss rises again at 18 |
| Paired ends | 12, 18 | The direction of travel remains unspecified |
| Wheel candidate | 18 | Best log loss at 18 despite slightly higher raw accuracy at 12 |
| Mirror candidate | 12, 18 | Lowest standalone discrimination among these roles |

For the lower band, Van images mistaken for Bus fell from 25.67% at S = 6 to 23.67% at 12 and rose to 26.33% at 18. The Bus recall rates were 73.33%, 74.67% and 75.33%. This illustrates a trade-off, without establishing the proposed within-class fragmentation mechanism. The experiment did not measure pairwise intersection of physical features, a continuous critical interval or a universal threshold for the word Bus. See results/precision.csv for both rates and the selection statistics. S = 6 is also used for cheap context and as a fallback for small patches.

## 3. Simulated removal and occlusion

Training used 54 procedural bodies at 36 views each, both complete and without mirror assemblies. New evaluation used 24 separate bodies, eight each of urban buses, vans and coaches, at 24 views each. Each silhouette supplies up to two mirror targets. Of 1,152 possible side-view pairs, 842 have at least six visible mirror or support pixels in the complete rendering. We score these same points under three observations.

- Full uses the complete binary silhouette.
- Removed deletes both mirror assemblies from the mesh before rasterization, retaining the camera and framing.
- Gap also removes a vertical strip 15% of the remaining silhouette width at a seeded random horizontal position. The strip is absent from training. This additional stress test was introduced after observing the removal experiment.

| Input | Method | Hits | Hit rate | At 0.05 | Median error | Median azimuth error |
|---|---|---:|---:|---:|---:|---:|
| full | V9 | 765/842 | 90.86% | 57.60% | 0.0421 | 2.03° |
| full | V10 coarse | 811/842 | 96.32% | 75.77% | 0.0272 | 2.15° |
| full | V10 fine | 811/842 | 96.32% | 77.43% | 0.0272 | 1.84° |
| full | V10 adaptive | 811/842 | 96.32% | 77.32% | 0.0273 | 1.96° |
| removed | V9 | 589/842 | 69.95% | 41.92% | 0.0613 | 4.48° |
| removed | V10 coarse | 776/842 | 92.16% | 65.32% | 0.0372 | 2.29° |
| removed | V10 fine | 787/842 | 93.47% | 69.36% | 0.0323 | 1.95° |
| removed | V10 adaptive | 787/842 | 93.47% | 68.88% | 0.0329 | 2.00° |
| gap | V9 | 572/842 | 67.93% | 40.74% | 0.0632 | 5.22° |
| gap | V10 coarse | 702/842 | 83.37% | 53.92% | 0.0464 | 3.39° |
| gap | V10 fine | 746/842 | 88.60% | 57.96% | 0.0418 | 2.80° |
| gap | V10 adaptive | 746/842 | 88.60% | 58.08% | 0.0418 | 2.80° |

The reference point is the visible centroid in the full rendering. Divide pixel displacement by full silhouette width and height separately, then take the Euclidean norm. A hit requires error ≤ 0.10. The stricter column uses 0.05. The inverse receives only the observed silhouette and derives its own box. The top hypothesis is used throughout. Median azimuth error is the absolute circular difference across camera views. The same vehicle contributes many correlated observations.

The gap lowered V10 adaptive performance to 746/842. In this setting 99.65% of views triggered fine geometry. Full and removed views triggered fine geometry on 82.47% and 80.21% of views. The coarse and fine models differ in profile resolution, Fourier order and forest size. V10 also uses more bodies, direct position supervision and explicit missing-mirror examples. The gain over V9 cannot be assigned to precision alone. The projected point does not reconstruct mirror shape, texture, real hidden surfaces or true motion. The test uses the same generator family as training.

On the 18 bodies previously used by V9, the removal score was 438/629 for V9 and 575/629 for V10 adaptive. The archive also records per-view visibility scores, modes and an oracle diagnostic. The oracle chooses the closest available candidate using truth and is excluded from the main rates.

## 4. Previously evaluated photographs

These results provide regression checks. Do not pool the two groups with the new images as a fresh test.

### V9 replication cohort

| Method | Hits | Accuracy | Bus recall | Van recall | Mean ms | P95 ms | CPU ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| V8 adaptive | 164/200 | 82.00% | 79.00% | 85.00% | 12.59 | 17.97 | 12.59 |
| V9 adaptive | 163/200 | 81.50% | 80.00% | 83.00% | 14.94 | 23.65 | 14.92 |
| V10 adaptive | 168/200 | 84.00% | 83.00% | 85.00% | 17.42 | 30.46 | 17.41 |
| V10 fast | 167/200 | 83.50% | 83.00% | 84.00% | 15.99 | 29.90 | 15.99 |

### Earlier pooled cohort

| Method | Hits | Accuracy | Bus recall | Van recall | Mean ms | P95 ms | CPU ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| V8 adaptive | 421/500 | 84.20% | 83.60% | 84.80% | 13.05 | 19.09 | 13.04 |
| V9 adaptive | 410/500 | 82.00% | 80.40% | 83.60% | 15.40 | 24.00 | 15.37 |
| V10 adaptive | 414/500 | 82.80% | 82.40% | 83.20% | 19.93 | 32.35 | 19.89 |
| V10 fast | 414/500 | 82.80% | 82.40% | 83.20% | 19.12 | 32.21 | 19.07 |

## 5. Exploratory lower-cost mode

After the primary measurements, profiling identified image resizing and histogram computation as major costs. A budget search over eight body layouts used training-fold outputs only. The new mode keeps S = 18 for the body, 12 for the upper band, 6 for both ends and skips the lower band. It retains the small-part branch for difficult images. These are same-run timings on the 400 photographs already examined above.

| Method | Hits | Accuracy | Bus recall | Van recall | Mean ms | P95 ms | CPU ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| V9 adaptive | 343/400 | 85.75% | 85.50% | 86.00% | 13.66 | 22.78 | 13.64 |
| V10 adaptive | 341/400 | 85.25% | 86.50% | 84.00% | 17.21 | 29.90 | 17.20 |
| V10 economy | 335/400 | 83.75% | 83.00% | 84.50% | 12.11 | 24.35 | 12.10 |

The economy mode reduced mean latency by 29.6% relative to V10 adaptive in this rerun. It corrected eight errors and introduced fourteen, reducing accuracy by 1.50 points. It remains an exploratory option. The original two baselines reproduced their exact decision traces across runs.

## Protocol

The 600 training photographs were held fixed. Open Images provides the labels. The new cohort was selected from unused upstream training records and withheld from this project. Photos retain backgrounds and have a labeled vehicle covering at least 20% of the image. Both categories are balanced. Exact IDs and image hashes are distinct across 1,700 photographs. Near duplicates and contextual correlations remain possible. This binary test does not measure open-set recognition or general scene understanding.

A single logical CPU on an Intel Xeon Platinum 8573C processed one image at a time. Each method ran independently from the same decoded RGB data in randomized order after three warm-ups. The timer includes any triggered segmentation, part search and ambiguity review. It excludes downloads, decoding, model initialization, compilation and requested visualizations. CPU ms measures process time. No GPU, energy meter or FLOP counter was used. The machine was shared, and wall times vary across runs. Paired tests are two-sided exact binomial tests on discordant predictions without multiplicity correction. This round compares the supplied algorithm versions. No external foundation model was measured on this cohort.
