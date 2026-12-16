# V13 test report · Motion, time and conditional projection

**The camera recovered useful relative structure on synthetic scenes without class labels.** It accepted 63.17% of initial corners on the main test. Among accepted pairs from different panels, depth ordering was correct 99.64% of the time. These two figures must be read together. Point tracking loses textureless, occluded and difficult regions.

## Protocol

The main test uses 24 procedural scenes with three to five textured planar layers including the background, rendered at 320 × 224 pixels. All surfaces draw from the same colour distribution. The simulator selects an unknown focal length, changes camera position and orientation along an analytic trajectory, and records eight irregularly spaced images through 0.71 s. The estimator gets linear and angular velocities at 200 Hz and timestamps. No depth map, surface label, focal length, precomputed correspondence, absolute pose or number of objects enters inference.

The camera trajectory is integrated from sampled rates, while the renderer evaluates its own analytic pose. Both share the same pinhole assumptions. The study tests application of supplied geometry to new observations. It does not show autonomous discovery of physical laws or performance on real cameras.

## 1. Structure and projection

| Condition | Scenes with depth | Initial corners accepted | Relative depth error | Cross-panel order | Local pair F1 | Held-out error |
|---|---:|---:|---:|---:|---:|---:|
| Translation and rotation | 24/24 | 63.17% | 0.35% | 99.64% | 81.65% | 0.075 px |
| Lateral translation and roll | 24/24 relative | 80.81% | Scale unknown | 99.68% | 75.04% | 0.045 px |
| Image and motion noise | 24/24 | 62.98% | 1.02% | 99.65% | 81.30% | 0.281 px |
| One moving panel | 24/24 | 52.76% | 0.38% | 99.63% | 76.02% | 0.073 px |
| Reported linear speed doubled | 24/24 | 63.17% | 100.06% | 99.64% | 81.65% | 0.075 px |

Depth error is the mean of scene medians of |estimated Z / true Z − 1| on accepted points. Ordering compares accepted pairs across different source panels. Pair F1 compares shared memberships over all complete tracks, including unassigned tracks as negative predictions. The ideal target includes the background layer. Counts are sparse groups, not complete object masks.

The noise case adds independent Gaussian perturbations with standard deviations of 3 RGB levels, 0.015 m/s and 0.006 rad/s per component. For the moving-panel case only 0.50% of fully tracked moving points passed the static check, compared with 97.74% of tracked static points. Rejection explains the small residual among surviving points. Rejection alone does not determine object velocity.

On the main test 600 initial corners per scene yielded 384.6 complete tracks and 379 accepted points on average. Only 61.01% of initial points were accepted and visible for evaluation at 1.02 s. Mean scene-median displacement error on this same subset was 14.46 px when copying the first position, 42.77 px under linear pixel extrapolation, 6.13 px using the measured camera motion and a common depth, and 0.075 px with per-point geometry. The motion path reverses direction. Only the two geometry methods receive the future motion. Visibility is computed by the evaluator. The extrapolation is conditional on this trajectory and is limited to sparse points.

The main fit took 83.44 ms on average per eight-frame sequence on one CPU thread. This includes tracking, pose integration, focal search and local grouping. It excludes rendering, reading files, later queries, optional clock alignment and plane fitting. In the baseline, 95.05% of accepted tracks had their true f/Z inside the conditional interval. Incorrect correspondences and parameter error can invalidate the interval. Doubling speed doubled inferred depth with no visible projection change. Correct image prediction alone cannot validate metric scale.

## 2. Timing and observability

The 13 conditions reuse the same 24 main seeds for 312 evaluations. No scene passed with pure rotation, a blank scene, an 80 ms motion-clock shift, fabricated equal frame intervals or omitted rotation rates on the mixed trajectory. A 10 ms clock shift left just 1 of 24 scenes with an accepted solution. Missing timestamps and missing motion were separate API checks that intentionally returned no depth. These results depend on this trajectory, timing pattern and thresholds. They do not imply a universal timing tolerance or a requirement for external motion in all vision systems.

The optional clock search used 12 additional scenes with another trajectory and irregular exposure schedules. Each was evaluated at zero offset and with one positive and one negative offset drawn in magnitude from 8 to 88 ms. No shifted trial initially passed. All 24 shifted trials recovered partial depth after correction. The median absolute offset error was 0.048 ms and the maximum was 0.094 ms. Average scene-median relative depth error was 0.30%, with 52.92% of initial corners accepted. All 12 synchronized controls remained usable. The search added 140 ms on average per shifted sequence. These are noiseless synthetic rates with a constant clock bias. A unit test verifies abstention when all six rates are constant, since a time shift then changes no integrated increments.

## 3. Spatial groups and physical identity

Each row covers 24 scenes. The local graph connects neighboring points with similar depth. Fragment merging fits a common plane to disconnected local regions. Consensus fits planes directly by deterministic geometric tests. The original and first ellipse cases informed development. The fresh group uses new seeds of the ellipse generator. The coplanar case repeats the first ellipse layouts with two panels placed on one common plane.

| Geometry | Local F1 | Merged F1 | Consensus F1 | Exact plane count, consensus |
|---|---:|---:|---:|---:|
| Original panels | 81.65% | 80.80% | 88.77% | 4/24 |
| Ellipses | 78.20% | 86.63% | 88.94% | 8/24 |
| Coplanar pair | 79.81% | 88.88% | 90.05% | 9/24 |
| Fresh ellipses | 74.98% | 85.25% | 87.12% | 6/24 |

The scores above use shared supporting plane as ground truth. With separate panel IDs as the target, coplanar consensus F1 falls to 86.69%. On fresh ellipses, consensus found 4.75 planes on average against 4 true planes. Merging produced 3.50 and counted correctly on 12/24 scenes. High pair agreement can coexist with incorrect group counts. A geometric response can describe several separate objects. More evidence is required to separate their identities.

The raw tables are [main summary](results/summary.csv), [per scene](results/scenes.csv), [clock search](results/clock.csv) and [surface comparisons](results/surfaces.csv). No weights were trained. All parameters, thresholds and structural assumptions are hand specified. The measurements are exploratory and limited to the included simulator.
