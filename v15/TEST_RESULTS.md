# V15 evaluation · What transfers to a new observation?

The learned decoder improved future-view colour error and panel grouping over the specified geometric estimator in the standard simulation. Fixed temporal averaging within the same residual architecture performed similarly. This experiment supports learning a transferable response rule. It provides no clear evidence that content-dependent attention is required.

## Protocol

Training used 320 synthetic scenes with seeds 0–319, five observations per sequence and one withheld RGB target. The training set contained 204,800 sampled pixel histories. Each run used 3,000 Adam steps of 192 samples. The decoder has 18,592 weights. Its 14,496-weight control replaces learned query-key attention with uniform prefix averaging and retains trainable value projections, residual paths and feed-forward layers. Matched initialisations 71, 72 and 73 shared data order. The control tests adaptive attention alongside the associated parameter difference.

Simulation uses 72 × 48 images of static, textured fronto-parallel panels. The first five timestamps span 0 to 1 second with three irregular intermediate exposures. The standard target lies between 1.07 and 1.27 seconds. The motion model is known. Its velocity and the target time are supplied. This protocol tests conditional prediction and differs from single-image pose recovery in V14. Scores across the two versions are not directly comparable.

The standard test uses 48 held-out seeds 2000–2047. Eight other conditions reuse seeds 2000–2023. There are 240 scene-condition pairs and 2,088 method runs with correlated conditions and repeated initialisations. The shifted depth condition was added as an exploratory check. Reported model means weight all three runs per scene equally. Baselines use the same candidate projections when applicable. The geometric method pools valid patch discrepancies and applies a soft minimum. Its scale 40 had the lowest RGB error among seven tested choices on development seeds 800–811.

## Standard forecasts

| Method | RGB MAE ↓ | Response MAE ↓ | Matched IoU ↑ | Pair F1 ↑ | ms per view |
|---|---:|---:|---:|---:|---:|
| Last frame | 17.77 | — | — | — | 0.01 |
| Analytic geometry | 9.45 | 0.864 | 54.31% | 80.76% | 20.94 |
| Fixed causal mean | 8.21 | 0.521 | 78.76% | 90.68% | 46.07 |
| Causal attention | 8.23 | 0.513 | 77.67% | 90.73% | 47.71 |

RGB MAE averages absolute channel error on 0–255. Response MAE measures inverse-depth error in simulator units. Groups are scored against visible panel IDs, including background. Matched IoU maximizes the sum of one-to-one overlaps and divides by the larger group count. Pair F1 scores unordered pairs sharing a group. Large regions dominate that metric. One CPU thread was requested for OpenCV and BLAS. Wall times include input transformation, prediction and grouping where applicable. They exclude rendering, scoring and disk I/O. The last-frame baseline only copies and rescales the image. No energy measurements were made.

The decoder improved matched IoU over geometry by 23.36 percentage points. A paired 95% percentile interval was +20.87 to +25.94 points. Relative to fixed averaging, the difference was −1.09 points with interval −2.33 to +0.08. Initialisation-specific decoder IoUs were 80.32%, 75.70% and 76.99%. The fixed means were 75.42%, 80.23% and 80.62%. The bootstrap resampled 48 scenes 10,000 times after averaging each scene across the three fixed runs. It does not estimate the uncertainty of retraining with other seeds.

## Visibility and interventions

Only 2.28% of standard target pixels on average had no observed counterpart. For each target point, the scorer projects its true depth into each input and checks the nearest panel ID. Lack of visibility includes disocclusion and points outside the image. Evaluator visibility is unavailable to the predictor. The decoder's prior-visible RGB MAE was **7.70**. Its unseen MAE was **31.01**, close to geometry at **31.46**. These are per-image means over nonempty subsets. The small unseen subset and constrained colour blending limit claims about completion.

| Intervention with initialisation 71 | RGB MAE | Matched IoU |
|---|---:|---:|
| Full input | 8.23 | 80.32% |
| Replace three interior timestamps with equal spacing | 10.46 | 71.27% |
| Repeat last RGB frame five times | 14.55 | 20.22% |
| Set velocity to zero | 28.42 | 19.75% |
| Use initial weights before training | 23.63 | 20.22% |

These are input corruptions with a fixed pipeline. They affect geometric sampling as well as neural features. They cannot isolate whether the network learned the laws of projection. The untrained run uses the same geometric sampling and grouping rules.

## Generalization checks

| Condition | Decoder MAE | Geometry MAE | Decoder IoU | Fixed mean IoU | Geometry IoU |
|---|---:|---:|---:|---:|---:|
| Motion rotated 90° | 8.76 | 9.85 | 74.89% | 74.67% | 52.33% |
| Star-shaped panels | 8.01 | 9.33 | 74.23% | 74.54% | 50.24% |
| Forecast at 1.66 s | 13.25 | 14.54 | 68.69% | 68.26% | 46.49% |
| Intermediate view at 0.46 s | 6.89 | 5.78 | 73.62% | 65.29% | 83.63% |
| Two coplanar panels | 7.90 | 9.04 | 81.61% | 80.39% | 55.86% |
| Two responses 0.65 units apart | 7.73 | 8.77 | 63.59% | 63.09% | 49.83% |
| Depth range shifted inward | 8.77 | 7.74 | 69.44% | 68.97% | 55.10% |
| Last observed view | — | — | 85.04% | 86.09% | 57.58% |

For the last observed view the target is already among the inputs. Only segmentation is scored. Interpolation uses observations on both sides of the query time. Geometry outperformed the learned models on interpolation. In the shifted condition, placing all response levels approximately between 4 and 9.7 improved the geometric estimator's relative colour accuracy. The decoder still had higher matched IoU. Spatial grouping and colour prediction should be judged independently.

These results concern motion-conditioned inference in a restricted simulator. They do not establish general 3D reconstruction, independent object motion, reliable recovery of hidden details, semantic vocabulary learning, or a biological theory of memory.

[All measurements](results/observations.csv) · [Summary](results/summary.csv) · [By initialisation](results/by_init.csv) · [Paired differences](results/paired.csv) · [Training curve](training.csv)
