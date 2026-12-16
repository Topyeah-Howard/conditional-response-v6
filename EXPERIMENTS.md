# Experimental progression from V6 to V17

The first seven releases ask three questions. Can the model distinguish a bus from a van? Can it locate a missing structure from one view? Can it allocate a limited amount of fine computation to the right place? Each question has its own ground truth and metric. Compare methods within a table before drawing conclusions across releases.

The [later simulations](#4-spatial-evidence-and-pixel-membership) examine what an observer can infer, what a memory should retain and which evidence warrants a correction. [Run the experiments](docs/REPRODUCING.md) or read the [proposed reasoning tests](docs/MEMORY.md).

## 1. Recognition and precision

**[V6](compare6/V6_COMPARISON.md)** used a single dominant foreground outline. On the original 300 Open Images pictures the vehicle classifier got 186 correct. Its mean CPU wall time was 9.28 ms per input. CLIP ViT-B/32 reached 269 correct in 70.87 ms under the same recognition protocol. Segmentation quality and classification accuracy are reported separately.

**[V7](v7/TEST_RESULTS.md)** tested whether more detail helped. Adaptive RGB measurements and the larger classification training set produced 246 correct on the same 300 pictures. Checking geometric alternatives did not change the first-choice count. Both the features and the training set changed from V6. V7 also recorded overlap and unresolved decisions alongside forced choices.

**[V8](v8/TEST_RESULTS.md)** made detailed measurements conditional on cheap previews. On the new 100 pictures the adaptive policy got 80 correct at 14.30 ms on average. Use the separate new group when assessing generalization. Earlier sets had already been inspected.

The original hypothesis allows a range of useful resolutions. A coarse description can admit visually similar outsiders, while very fine details can fragment a category. The observed trade-offs depend on the task and cohort. The experiments have yet to establish a universal critical interval. Later releases also vary which regions receive extra computation.

## 2. Inverse projection and a measurement correction

**[V9](v9/TEST_RESULTS.md)** introduced landmarks and part relations. Wheel localization improved over a fixed guess, but recognition on the 200 new photographs was 81.5% compared with V8 at 82.0%. **[V10](v10/TEST_RESULTS.md)** then varied precision by part and predicted likely mirror locations from silhouettes.

**Read the [V11 replay](v11/results/legacy_audit.csv) before quoting V9 or V10 removal results.** Material-based removal left indicator pixels on some renderings, which could reveal part of a missing assembly or change the bounding box. Replaying the original targets with every assembly face removed gave the following within-version corrections.

| Historical test | Original | Corrected | Corrected hits |
|---|---:|---:|---:|
| V9 | 69.6% | 60.10% | 378 / 629 |
| V10 | 93.47% | 76.25% | 642 / 842 |

The denominators differ. The historical source and tables remain available to reproduce the original measurements. Use the tagged generator in [V11](v11/render11.py) for new removal tests. The correction concerns simulated missing parts only.

**[V11](v11/TEST_RESULTS.md)** used relative locations of wheel candidates, glazing and body boundaries. With a reference silhouette and aligned RGB it located 773 of 841 missing mirror centroids within the stated tolerance. On the separate 18-body textured test, RGB alone gave 44 of 626 hits. Providing the foreground raised that count to 553. These tests measure projected location. They cannot demonstrate unique recovery of invisible 3D geometry.

## 3. Spending computation on uncertain or changing regions

**[V12](v12/TEST_RESULTS.md)** introduced a spatial budget and a cache. Under the same 64-tile budget on 540 photographs, adaptive sampling improved boundary F1 by 2.16 percentage points over uniform sampling. The IoU change of 0.16 points was inconclusive. On 24 controlled sequences the cache reduced average latency from 20.62 to 14.85 ms. The sequences were constructed from still images.

The [arrival test](v12/arrival.py) exchanges which vehicle appears first while holding the final image fixed. An optional foreground union improved joint mask IoU from 54.09% to 87.52% on those paired trials. The system has no explicit object identities. Changes can also come from an occluder or camera motion.

On V11's textured test, V12 reached 559 of 626 mirror hits, with most of the gain already present in a newly trained coarse model. On blurred JPEG composites with photographic backgrounds the adaptive result was 20 of 217. Generalization to clutter remains the central limitation. A useful next control would vary background, blur and compression independently.

## 4. Spatial evidence and pixel membership

**[V13](v13/TEST_RESULTS.md)** integrates observer velocity and angular rate between irregular exposures. The fitted geometry gave 0.075 px mean scene-median error on accepted points visible in the held-out view. Only 61.01% of initial corners qualified. Doubling the reported linear speed doubled inferred depth with almost no change to image error. A good projection alone cannot establish physical scale. [Trajectory results](v13/results/summary.csv) · [Clock controls](v13/results/clock.csv)

**[V14](v14/TEST_RESULTS.md)** asks which pixels belong together. A common plane may cover several objects. In the coplanar control, splitting visible support into regions raised matched IoU from 55.2% to 86.5%. For a new view of a mapped scene, the verified method achieved 99.22% precision on predicted same-panel pairs but recovered only 45.31% of true pairs. Its pair F1 of 61.81% trailed the appearance method at 67.04%. Missing evidence accounts for most of the gap. [Pair counts and coverage](v14/results/summary.csv) · [Identical inputs](v14/results/twins.csv)

## 5. Learning and checking an expectation

**[V15](v15/TEST_RESULTS.md)** trains a small causal decoder using a withheld RGB exposure. Motion and the requested time define the candidate projections. A fixed causal mean performed similarly to content-dependent attention, so this comparison does not establish a need for adaptive attention inside the decoder. Colour error rose from 7.70 on previously visible samples to 31.01 on unseen samples. [Paired differences](v15/results/paired.csv)

**[V16](v16/TEST_RESULTS.md)** separates forecasting from learning. An empty readout cannot advance the optimizer or measured history. On shifted-depth scenes, matched IoU rose from 73.21% frozen to 86.61% after direct adaptation. Standard-scene IoU fell from 80.45% to 67.02%. Selecting between the reference and adaptive network recovered the standard score, at the cost of retaining both. Intermediate depths remained a harder case. [State audit](v16/results/invariance.csv) · [Overlap test](v16/results/stress_means.csv)

## 6. Which observations can change memory?

**[V17](v17/TEST_RESULTS.md)** freezes the temporal decoder and adapts a local response for each registered region. Screening a region gives it priority for inspection. A fine check can collect evidence, and a later check can replace a response. In the standard simulation, a budget of three checks per active round used 33 checks per scene against 242 for full review. At the same budget, checking the oldest regions first recovered only 29.69% of persistent changes. [Main results](v17/results/summary.csv)

In the follow-up study, delaying the second check by at least three rounds avoided all false writes during three-round disruptions. Six-round disruptions fooled that policy at every affected site. A timing rule cannot always resolve a cause. [Spacing study](v17/results/spacing_summary.csv)

**[Context experiment](v17/context/TEST_RESULTS.md).** A 40-parameter network predicts a central response from neighbouring responses. Under the same forward input, independent motion and a local fault could require opposite decisions. Reversing the camera helped because the simulated fault kept its sign in sensor coordinates. The network makes a recommendation. It does not train the V17 local memory automatically.

**[Review experiment](v17/review/TEST_RESULTS.md).** The review tool separates keeping a verified event from teaching it as a general pattern. Training on the eight verified exceptions changed independent-motion MAE from 2.3752 to 2.3739 relative to the parent. This small change provides little evidence of a gain. The stronger result concerns traceability. Withdrawing R019 and replaying the approved examples restored the reference run's weight hash. [Decisions](v17/review/results/decisions.csv) · [Fingerprints](v17/review/results/withdrawal.json)
