# V16 evaluation · Observation-gated continual learning

**Result.** On held-out scenes with the newly observed depth distribution, the guarded system reduced mean RGB error from 9.12 to 7.76 and improved matched region IoU from 73.21% to 86.61%. During 36 full blackouts it produced forecasts with no learning or history writes. The system preserved its original performance on standard scenes by choosing the frozen reference. Its adaptive branch alone showed substantial forgetting.

## What counted as learning

The simulator renders 72 × 48 RGB frames of static, textured fronto-parallel panels. The camera translates at a supplied constant lateral velocity. A V15 decoder combines 13 projection candidates through two temporal attention blocks. V16 propagates missing sensor samples through projection and patch comparisons. Candidates without a sample use another supported colour where possible. Pure fallback estimates never act as labels. The baseline uses frozen V15 weights with this same V16 input processing.

Twelve shifted-range clips, seeds 5100–5111, each supply five initial measurements and five subsequent events. The schedule is one partial readout, one full frame, a complete blackout, a second partial readout and one more full frame. The two partial frames each lose a randomly positioned vertical strip covering one third of the image. Observation history restarts between clips. Neural parameters and optimizer state persist. Initial weights 71, 72 and 73 are separate runs on the same clips. This gives 180 events per method with 72 partial, 72 full and 36 missing readouts. Events and repeated initialisations are correlated.

The program forecasts before committing each measurement. It scores predictions using simulator truth outside the learner, including bytes unavailable to the sensor. Only valid sensor pixels with historical sampling support can supply a training target. Neither panel identities nor depth values enter training. The sensor mask is supplied externally.

## Missing-data audit

| Test | Observed outcome |
|---|---|
| Full blackout | 36/36 events left measured history, adaptive weights, optimizer and sampler unchanged |
| Nonempty readouts | 144/144 triggered a correction in the adaptive branch |
| Measured pixel events across three runs | 414,720 |
| Eligible pixel events before minibatch sampling | 399,171 |
| Replace missing bytes with random values and mutate extra forecasts | 180/180 paired state hashes matched |
| Replay the complete trajectory | 3/3 final adaptive weight hashes matched the benchmark |
| Unit tests | 9 passed, including checkpoint continuation and rejection of a prediction as an observation |

Each adaptive run made 384 Adam steps. The audit compares full SHA-256 fingerprints after every event. The missing-data result is a property of the measured-data path under a trustworthy validity map. It cannot detect a fabricated image marked as genuine by an external caller.

## New scenes after adaptation

Each condition uses 32 held-out scenes, seeds 6100–6131, and three initialisations. Only the first five frames of each scene enter inference. No gradient steps are performed on these test scenes. The label 'old' refers to the original distribution, with previously unseen scene instances. Samples are paired across conditions.

| Test distribution | Method | RGB MAE ↓ | Response MAE ↓ | Matched IoU ↑ | Pair F1 ↑ | Forecast ms |
|---|---|---:|---:|---:|---:|---:|
| standard | frozen | 8.75 | 0.491 | 80.45% | 91.50% | 48.4 |
| standard | direct | 13.91 | 1.238 | 67.02% | 79.55% | 46.5 |
| standard | replay | 9.04 | 0.557 | 76.26% | 89.58% | 45.6 |
| standard | guarded | 8.75 | 0.491 | 80.45% | 91.50% | 75.4 |
| shift | frozen | 9.12 | 0.547 | 73.21% | 90.72% | 44.8 |
| shift | direct | 7.76 | 0.300 | 86.61% | 93.41% | 44.4 |
| shift | replay | 7.79 | 0.324 | 79.49% | 92.56% | 44.0 |
| shift | guarded | 7.76 | 0.300 | 86.61% | 93.41% | 69.5 |
| shape | frozen | 8.47 | 0.441 | 75.35% | 93.70% | 46.1 |
| shape | direct | 14.37 | 1.287 | 62.96% | 83.98% | 45.5 |
| shape | replay | 8.69 | 0.496 | 73.87% | 93.12% | 44.7 |
| shape | guarded | 8.47 | 0.441 | 75.35% | 93.70% | 71.8 |

* **Frozen** keeps the initial network unchanged.
* **Direct** updates the entire adaptive network on new measurements.
* **Replay** reserves half of each training batch for earlier measured examples from twelve independent standard scenes, seeds 4100–4111. It has access to this extra archive.
* **Guarded** selects between frozen and direct using measured history. It shares the direct branch's learning trajectory. No future target, simulator ID or distribution label participates in the decision.

Standard scenes span roughly 2 to 11.8 inverse-depth response units, with random jitter. Shifted scenes span 4 to 9.7 with smaller jitter. The shape condition replaces familiar panel silhouettes with stars in the original depth range. The selector used the reference on all standard and shape tests, and the adaptive model on all shifted tests. This clean separation depends on the simulator distributions.

**Overlap stress test.** A separate exploratory set of 24 scenes, seeds 6500–6523, placed the response levels halfway between the two ranges. Across 72 forecasts the gate chose the adaptive model twice. RGB MAE rose from 8.48 frozen to 8.57 guarded. Matched IoU was 73.86% frozen and 73.89% guarded. The direct model reached 79.06% IoU but had 13.41 RGB error. The selection criterion uses colour error. It cannot guarantee simultaneous improvement of segmentation.

## During the observation stream

Over the 180 forecasts, full-image MAE fell from 12.86 frozen to 9.73 guarded and matched IoU rose from 52.57% to 65.83%. On full blackouts MAE was 10.28 frozen and 9.08 guarded. These values use the evaluator's hidden truth. The blackout contributes zero optimizer steps. Its error is unknown to the live observer.

The guarded forecast averaged 72.5 ms during the stream. For nonempty observations, a separate direct update averaged 49.6 ms. Measurements are CPU wall times with OpenCV and BLAS set to one thread. Forecast timing combines shared input preparation, the selected forward pass, region grouping and, when applicable, the gate check. It excludes file I/O, rendering, score calculation and audit hashing. The example CLI performs additional checks. No energy or FLOP measurement was made.

RGB MAE averages absolute channel deviations on 0–255. Response MAE measures error in the simulator's inverse-depth units. Matched IoU maximizes one-to-one region overlaps and divides their sum by the larger group count. Pair F1 uses unordered pixel pairs assigned to a common group. The fixed grouping algorithm smooths predicted responses and separates connected components. Unknown areas of a forecast can receive provisional groups for evaluation. They never become measured labels.

The tests demonstrate adaptation under restricted, simulated motion and known sensor availability. There is no test of arbitrary real photographs, independent object motion, long-term convergence, or distinguishing an occluder from a sensor failure without a validity signal.

[Held-out results](results/held_out.csv) · [Stream forecasts](results/rolling.csv) · [Observation updates](results/readouts.csv) · [Perturbation audit](results/invariance.csv) · [Overlap stress](results/stress.csv)
