# V12 test report | Attention and foreground segmentation

**At equal fine-sampling cost, spatial attention improved boundary F1 on 540 photos by 2.16 percentage points. The change in overall foreground IoU was inconclusive.** On controlled sequences, temporal reuse saved work. The appearance of a second car redirected sampling even when the final RGB was held fixed across histories. These measurements establish allocation behavior. They do not establish semantic recognition of every object in the scene.

## 1. Real photos, one frame at a time

Every policy sees the same decoded RGB, with no mask, box, prompt or camera parameters. The target is one annotated foreground object. IoU is the intersection divided by the union, averaged by picture. Boundary F1 matches inner boundaries in a square neighborhood of radius 1% of the short image side rounded up. Only segmentation is timed.

| Method | Fine tiles | Mean IoU | Boundary F1 | Mean ms | CPU ms |
|---|---:|---:|---:|---:|---:|
| V11 original foreground path | — | 61.96% | 27.61% | 9.75 | 9.74 |
| V12 coarse | 0 | 63.62% | 29.00% | 16.78 | 16.77 |
| V12 uniform | 64 | 63.77% | 30.29% | 22.63 | 22.61 |
| V12 adaptive | 64 | 63.93% | 32.45% | 22.55 | 22.53 |
| V12 dense | 256 | 63.90% | 33.30% | 41.97 | 41.94 |

V12 adaptive took 46.3% less time than dense inference. Its boundary F1 was 0.86 points lower. V11 was much faster than either. Fine tiles count an actual sparse network evaluation of 196 pixels each. The initial full-image pass, scheduling and output processing explain why skipping 75% of fine probes saves less than 75% of elapsed time. No GPU, wattage or energy measurements were taken.

The four V12 variants share the same weights. Uniform uses a predetermined dispersed tile order. The adaptive minus uniform change was +0.16 percentage points for IoU (paired 95% interval −0.32 to +0.65) and +2.16 points for boundary F1 (+1.58 to +2.71). The V11 comparison also changes training, domain selection and coarse features.

| Open Images group | Images | V11 IoU | Uniform IoU | Adaptive IoU | Dense IoU | Uniform boundary F1 | Adaptive boundary F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Bus and van | 300 | 74.22% | 74.80% | 75.19% | 75.19% | 32.23% | 34.23% |
| Eight other represented classes | 160 | 41.76% | 46.22% | 45.75% | 45.60% | 26.08% | 28.15% |
| Four held-out classes | 80 | 56.41% | 57.52% | 58.05% | 58.19% | 31.45% | 34.35% |

The average hides a decline against uniform for the eight represented nonvehicle classes. The learned gate routed 10 of 540 real photos through the render model. A wrong coarse proposal can still receive high attention.

## 2. Repeated observations

We constructed 24 sequences of 16 frames from 12 rendered vehicles and 12 real vehicle photos. The protocol repeats each initial image, adds mild noise, moves a rectangular occluder, restores the scene, pans horizontally, then cuts to another photograph. The cut destinations are reused across source types. These 384 observations are controlled transformations of still images, without measured camera trajectories or natural video dynamics.

| Policy | Mean fine tiles | Mean IoU | Boundary F1 | Mean ms | P95 ms |
|---|---:|---:|---:|---:|---:|
| Full refinement every frame | 256.0 | 83.52% | 68.88% | 40.28 | 43.96 |
| Adaptive, history reset every frame | 64.0 | 83.16% | 68.04% | 20.62 | 22.82 |
| Uniform with memory | 36.8 | 82.14% | 66.74% | 14.85 | 23.21 |
| Adaptive with memory | 36.8 | 83.14% | 68.74% | 14.85 | 23.21 |

Memory cut average latency by 28.0% relative to resetting the same policy. P95 did not improve. On the 96 exact repeats immediately after initialization, the adaptive policy used nine fine tiles and averaged 4.31 ms versus 20.40 ms when reset. It revisited 54.4 tiles per frame with the occluder and 64 on pans. All 24 cuts cleared the cache. A moving foreground, camera movement and a moving distractor can all trigger change. No claim of camera-motion invariance follows.

## 3. A newly visible stationary target

For each of 18 synthetic pairs, the model saw one stationary vehicle five times. Then both appeared together for three frames. We swapped which one appeared first, giving 36 histories with pairwise identical final scenes. The experiment scores the first two-vehicle frame. Coverage is the fraction of the target's visible pixels inside newly probed tiles. It is a measure of where computation went.

| Schedule | Mean new tiles | Earlier vehicle coverage | Arriving vehicle coverage |
|---|---:|---:|---:|
| Uniform with memory | 31.03 | 14.15% | 17.18% |
| Adaptive with memory | 31.03 | 33.50% | 99.28% |
| Adaptive with history reset | 64.00 | 89.50% | 89.50% |

With memory the default single component retained only 66.38% of arriving pixels. We then added an exploratory component-union output. On the same 36 histories it retained 99.46% of arriving pixels and 97.58% of earlier pixels. IoU against the union of both vehicles increased from 54.09% to 87.52%. The fraction of background pixels included rose from 3.20% to 3.40%. The vehicles can still merge and the algorithm does not track identities.

The union is optional. Against one designated real object, IoU changed from 75.19% to 75.18% on vehicle photos, 45.75% to 44.88% on other represented classes and 58.05% to 57.91% on held-out classes. Single-object labels cannot validate the other detected regions. The arrival experiment combines temporal novelty, cached evidence and uncertainty. It does not isolate semantic familiarity.

## 4. Does this recover missing structure?

The unchanged V11 relations projector predicts mirror centroids after full assembly removal. A target must cover at least six pixels in the intact render. A hit requires Euclidean position error at most 0.10 after dividing offsets by intact vehicle width and height separately. The metric concerns projected centroids. It gives no guarantee about reconstructed depth, appearance or real missing mirrors.

| Foreground method | Textured, 432 views, 626 targets | Blurred photo composites, 144 views, 217 targets |
|---|---:|---:|
| V11 RGB | 44 / 626 · 7.03% | 17 / 217 · 7.83% |
| V12 coarse | 476 / 626 · 76.04% | 27 / 217 · 12.44% |
| V12 uniform | 498 / 626 · 79.55% | 21 / 217 · 9.68% |
| V12 adaptive | 559 / 626 · 89.30% | 20 / 217 · 9.22% |
| V12 dense | 561 / 626 · 89.62% | 23 / 217 · 10.60% |
| Supplied true mask | 553 / 626 · 88.34% | 192 / 217 · 88.48% |

The first column reuses the V11 benchmark. A coarse model trained on similar procedural textures already accounts for most of the gain. Adaptive sampling added 9.74 points over uniform (body bootstrap interval +7.18 to +12.60). True masks are a reference input. A slightly different mask can shift an imperfect projector across the hit threshold.

The second column uses different bodies, photographic backgrounds, Gaussian blur and JPEG quality 80 together. It tests a combined shift and cannot isolate the effect of any one change. The gate selected the synthetic route for 431 of 432 textured views and 22 of 144 compressed composites. Adaptive mask IoU fell from 99.76% to 59.87%. Even though composite IoU beat uniform by 3.50 points, mirror hits fell by one. Better average pixel overlap can leave the bounding box and structural landmarks inaccurate. The true-mask result makes foreground estimation a priority for this shift.

## 5. Data, measurements and limits

- The original V6 manifest contains 800 training pictures, 80 calibration pictures and 540 test pictures with distinct IDs and source hashes. The test set is a reused large-object selection, not a representative sample of natural scenes. The eight additional training classes are cat, dog, bird, horse, flower, bottle, guitar and coffee cup. Held-out target classes are fish, fixed-wing aircraft, truck and cake. They may occur in training backgrounds.
- A new gate, render network and sparse refinement network used training data only. The 648 synthetic training observations come from 54 vehicle bodies and include texture, photographic composites, blur and noise. The new networks used fixed schedules of 12 and 14 epochs and reached their epoch caps. The fine network used in-sample coarse outputs during training. Evaluation bodies come from disjoint 18- and 24-body splits. The older challenge and a development subset were inspected previously. Treat these tests and the post hoc union as exploratory.
- Measured on an Intel Xeon Platinum 8573C with one CPU thread per run, warm batch size one, randomized method order, excluding loading, decoding, compilation, explicit stream reset, diagnostics export, optional union and projection. Still and clip inference ran separately. A second CPU task overlapped part of the synthetic run. CPU time is process time. The recorded wall times describe this environment.
- Paired percentile intervals use 3,000 resamples by real image or by procedural body, with no multiple-testing adjustment. Real-photo results measure segmentation only. No new bus classification benchmark or general vision model comparison was run.
- See results/pooled.csv, summary.csv, paired.csv, events.csv, arrival_summary.csv and union.csv. Raw observations are in still.csv, clips.csv and arrival.csv. Reproduction steps and the estimator definition appear in README.md.
