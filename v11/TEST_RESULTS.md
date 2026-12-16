# V11 | Do vehicle parts help predict one another?

**V11 can predict missing mirror positions in controlled scenes. Complex backgrounds remain a major failure case.** On the additional 18-body test, RGB-only projection reached 89.78% on uniform backgrounds, 86.42% on noisy gradients and 7.03% on textured backgrounds. Giving the model the true foreground on those same textured scenes raised the score to 88.34%. On real photo classification, the new structural branch did not surpass V9 or V10. No real-photo mirror ground truth was available.

## Correction to the previous mirror removal experiment

The V9 and V10 generators removed faces with material codes 8 and 9. Urban buses and coaches also have a small indicator on each mirror housing that uses material 7. The indicators remained in some nominally missing-mirror observations. Even a few pixels outside a vehicle can shift the foreground bounding box. The earlier claims of 69.6% for V9 and 93.47% for V10 overstate performance when the entire assembly is missing.

The replay below holds the old networks, camera, targets, eligibility and score threshold fixed. Only the face removal rule changes. Changed input counts eligible side-view points for which the two rasterized input masks differ. The denominator differs between the original releases. These are within-version corrections. This defect concerned the simulated removal experiment. Historical photo classification scores used unmodified pictures.

| Model | Eligible | Changed input | Old hits | Removed completely | Corrected rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| V9 | 629 | 333 | 438 | 378 | 60.10% |
| V10 | 842 | 452 | 787 | 642 | 76.25% |

V11 tags each assembly while constructing its geometry and removes every tagged face, including its indicator, glass, mount and support. The new V11 forests and real-photo combination heads were fitted again after this fix. V10 remains frozen, including as one contributor to V11 fusion. The pure V11 relationship model and capacity-matched controls use the corrected renders. The new targets include visible indicator pixels. The old targets are retained solely for the audit. The V11 evaluation cohorts were inspected before the correction. Results after the fix are reruns on those cohorts.

## 1. Photographs with no supplied geometry

The primary cohort contains 200 Bus and 200 Van images not used for fitting. Every method receives the same decoded RGB pixels. Accuracy counts one forced choice on all images, even for ambiguous verdicts. The optional projection export is outside the recognition timer.

| Method | Hits | Accuracy | Bus recall | Van recall | Mean ms | P95 ms | CPU ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V9 adaptive | 343/400 | 85.75% | 86.00% | 85.50% | 14.99 | 24.07 | 14.89 |
| V10 adaptive | 337/400 | 84.25% | 85.50% | 83.00% | 18.32 | 31.41 | 18.28 |
| V10 economy | 334/400 | 83.50% | 81.00% | 86.00% | 12.67 | 25.38 | 12.64 |
| V11 plain | 332/400 | 83.00% | 82.50% | 83.50% | 15.80 | 25.73 | 15.65 |
| V11 cues | 333/400 | 83.25% | 82.50% | 84.00% | 16.93 | 29.65 | 16.84 |
| V11 relations | 333/400 | 83.25% | 82.50% | 84.00% | 17.67 | 30.83 | 17.59 |
| V11 adaptive | 333/400 | 83.25% | 82.50% | 84.00% | 16.78 | 30.99 | 16.62 |

V11 adaptive scored 333/400 versus 337/400 for V10 adaptive and 343/400 for V9 adaptive. This round offers no reason to replace V9 for still-image classification. V11 plain uses only broad visual regions. Cues adds a silhouette profile, upper-band responses and wheel proposals. Relations adds relative features, the companion forecast and agreement signals. The V11 adaptive verdict gave 329 single-label decisions with 89.36% accuracy, 41 overlaps and 30 unresolved cases. These three fixed-schedule variants share the same high-precision crop schedule and fit separate combination heads.

### Paired predictions on the primary cohort

| Reference | Candidate | Corrected | Regressed | Change | Paired p |
| --- | ---: | ---: | ---: | ---: | ---: |
| V10 adaptive | V11 adaptive | 6 | 10 | -1.00% | 0.4545 |
| V9 adaptive | V11 adaptive | 20 | 30 | -2.50% | 0.2026 |
| V10 economy | V11 adaptive | 11 | 12 | -0.25% | 1.0000 |
| V11 plain | V11 cues | 4 | 3 | 0.25% | 1.0000 |
| V11 cues | V11 relations | 0 | 0 | 0.00% | 1.0000 |
| V11 relations | V11 adaptive | 0 | 0 | 0.00% | 1.0000 |
| V11 plain | V11 adaptive | 4 | 3 | 0.25% | 1.0000 |

Positive changes favor the candidate. Two-sided exact binomial tests use the discordant pairs. They are exploratory, with no multiple-comparison correction. Wilson intervals for single rates and selective-decision counts appear in results/summary.csv.

### Is disagreement a useful reason to increase precision?

All V11 variants use the same two initial stopping rules. Plain, cues and relations then always upgrade difficult cases. Adaptive can stop after inspecting consistency. The offline control spends exactly the adaptive number of upgrades on the smallest absolute margins. It uses the recorded low and high scores and does not consult labels when ordering cases. Different selections counts images whose upgrade status changes. The four hit columns use all 400 photographs per cohort.

| Cohort | Eligible | Upgraded | Different selections | Adaptive hits | Margin-only hits | All eligible | None |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| New | 155 | 104 | 2 | 333 | 333 | 333 | 326 |
| Previous | 147 | 84 | 4 | 338 | 338 | 338 | 334 |

On the current 400 photos, 155 reached the consistency stage and 104 received a finer pass. The comparable relations mode spent 155 upgrades. First choices were identical. Changing the selection rule to absolute margin alone altered just two upgrade decisions without changing the number of correct predictions. This test provides no evidence that the disagreement term improves on margin-only routing.

### Regression check on the previous 400 V10 images

| Method | Hits | Accuracy | Bus recall | Van recall | Mean ms | P95 ms | CPU ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V10 adaptive | 341/400 | 85.25% | 86.50% | 84.00% | 25.26 | 61.13 | 18.13 |
| V11 cues | 338/400 | 84.50% | 85.00% | 84.00% | 24.96 | 60.87 | 16.88 |
| V11 relations | 338/400 | 84.50% | 85.00% | 84.00% | 24.75 | 61.20 | 17.41 |
| V11 adaptive | 338/400 | 84.50% | 85.00% | 84.00% | 22.75 | 59.50 | 16.44 |

## 2. Synthetic geometry with a reference silhouette

The main experiment uses 24 unseen-by-training bodies, eight per family, at 24 views each. It scores 841 side-view targets that occupy at least six pixels in the original render. The original centroid of visible assembly pixels is the target even after removal. Error is Euclidean distance after dividing horizontal displacement by full vehicle width and vertical displacement by full vehicle height. A hit requires an error of at most 0.10. The stricter column uses 0.05. Size MAE averages normalized absolute width and height errors over visible targets with an extent prediction. It is expressed as a fraction of vehicle dimensions. It does not measure relative error against the mirror itself.

Full means an intact vehicle. Removed deletes both complete assemblies. Gap additionally hides a seeded vertical band spanning 15% of the remaining body width. V10 and outline receive only the binary silhouette. Cues, relations and fused see the aligned color observation as well as the silhouette. Misaligned uses the same relation model with RGB reflected horizontally and the original mask retained. This is a deliberate input inconsistency.

| Input | Method | Hits | Rate | At 0.05 | Size MAE | Visibility | Median azimuth error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| full | V10 | 803/841 | 95.48% | 74.20% | — | 98.52% | 1.77° |
| full | outline | 810/841 | 96.31% | 78.12% | 0.97% | 98.52% | 1.75° |
| full | cues | 812/841 | 96.55% | 77.17% | 0.94% | 98.70% | 1.75° |
| full | relations | 812/841 | 96.55% | 77.05% | 0.97% | 98.87% | 1.65° |
| full | fused | 811/841 | 96.43% | 76.22% | 0.96% | 99.05% | 1.64° |
| full | misaligned | 749/841 | 89.06% | 65.52% | 1.20% | 95.92% | 2.67° |
| removed | V10 | 629/841 | 74.79% | 49.82% | — | 92.71% | 3.13° |
| removed | outline | 713/841 | 84.78% | 59.81% | 1.35% | 95.40% | 2.05° |
| removed | cues | 761/841 | 90.49% | 62.54% | 1.18% | 96.79% | 1.67° |
| removed | relations | 773/841 | 91.91% | 63.14% | 1.12% | 97.74% | 1.68° |
| removed | fused | 724/841 | 86.09% | 59.57% | 1.17% | 97.14% | 1.73° |
| removed | misaligned | 518/841 | 61.59% | 37.93% | 1.68% | 84.20% | 6.24° |
| gap | V10 | 602/841 | 71.58% | 45.07% | — | 91.06% | 4.21° |
| gap | outline | 669/841 | 79.55% | 51.96% | 1.56% | 93.92% | 3.42° |
| gap | cues | 685/841 | 81.45% | 52.79% | 1.49% | 94.36% | 3.38° |
| gap | relations | 690/841 | 82.05% | 52.56% | 1.43% | 94.18% | 3.56° |
| gap | fused | 661/841 | 78.60% | 48.99% | 1.46% | 94.44% | 3.58° |
| gap | misaligned | 456/841 | 54.22% | 31.03% | 1.97% | 81.77% | 10.15° |

Visibility is the predicted probability, thresholded at 0.5, that a mirror would have met the visibility rule in the original view. Its denominator includes both sides of all 576 views. It is a forecast about the intact vehicle and does not detect whether a mirror actually exists in the altered picture. Median absolute azimuth error uses circular distance. The archive includes visibility sensitivity, specificity, Brier score and count of valid size estimates.

### Effect of structure and uncertainty

| Input | Reference | Candidate | Change | 95% interval | Bodies better | Bodies worse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| full | V10 | fused | 0.95% | 0.00% to 1.92% | 9 | 3 |
| full | cues | relations | 0.00% | -1.07% to 1.08% | 6 | 6 |
| full | outline | relations | 0.24% | -0.95% to 1.31% | 10 | 5 |
| full | misaligned | relations | 7.49% | 6.12% to 9.00% | 24 | 0 |
| removed | V10 | fused | 11.30% | 8.65% to 13.95% | 18 | 1 |
| removed | cues | relations | 1.43% | -0.12% to 3.10% | 10 | 5 |
| removed | outline | relations | 7.13% | 5.54% to 8.76% | 20 | 1 |
| removed | misaligned | relations | 30.32% | 27.95% to 32.74% | 24 | 0 |
| gap | V10 | fused | 7.02% | 4.73% to 9.18% | 17 | 2 |
| gap | cues | relations | 0.59% | -1.30% to 2.50% | 10 | 8 |
| gap | outline | relations | 2.50% | 0.12% to 4.87% | 11 | 8 |
| gap | misaligned | relations | 27.82% | 24.56% to 31.20% | 24 | 0 |

Changes are differences in hit rate. These percentile intervals use 10,000 resamples of whole bodies stratified within each family. Angles and both sides stay together. With only 24 bodies, uncertainty about other vehicle designs remains substantial. The misaligned control tests sensitivity to incorrect cross-channel alignment. It does not isolate a benefit of explicit relationships. The comparison between cues and relations addresses that narrower question.

In the complete-removal condition, adding image cues to the V11 silhouette improved the count from 713 to 761. Explicit relationship features raised it further to 773. That last change is +1.43 percentage points, with a body-bootstrap interval of −0.12 to +3.10 points. Under added occlusion it is +0.59 points, with an interval of −1.30 to +2.50 points. Correct alignment is important, but these tests do not establish a reliable gain from the explicit relationship features beyond the local measurements.

The standalone V11 relationship projector is the RGB export default, selected after inspecting these comparisons. It outperformed the optional fusion of V10 and V11 when the assemblies were removed. This choice uses evaluation evidence. It needs another independent replication. The standalone model still uses an inherited continuous Fourier prior as one component of location prediction. Its tree models were retrained on the corrected inputs. The higher accuracy relative to frozen V10 also reflects the corrected training protocol.

## 3. What happens when only RGB is available?

As a diagnostic on V10 and the optional fusion model, the frozen vehicle segmenter estimates the foreground from each of the same 576 renderings. Neither estimator receives a target box, camera parameter or binary reference mask. A failed crop is a miss. The table uses the original learned foreground branch for both methods.

| Input | Method | Hits | Rate | Mean mask IoU |
| --- | ---: | ---: | ---: | ---: |
| full | V10 | 108/841 | 12.84% | 0.70 |
| full | fused | 109/841 | 12.96% | 0.70 |
| removed | V10 | 99/841 | 11.77% | 0.69 |
| removed | fused | 105/841 | 12.49% | 0.69 |
| gap | V10 | 143/841 | 17.00% | 0.65 |
| gap | fused | 168/841 | 19.98% | 0.65 |

The geometric branch depends strongly on the estimated outline. Because the initial RGB check exposed this failure, an additional optional projection route fits a color plane to the image border. It accepts that mask only on a sufficiently regular background and otherwise uses the frozen segmenter. Classification and its timings above remain unchanged.

### Default V11 relationship projector with automatic foreground selection

The first three blocks below repeat the 24-body test using the standalone relationship projector. The last three blocks use a separate challenge with 18 more bodies and both mirror assemblies removed. Each of its 432 views is observed on a uniform background, a different linear color gradient with noise, and an irregular interpolated texture. The learned and automatic rows use RGB alone. The reference row supplies the true mask to quantify sensitivity to foreground error. Comparisons reuse the same camera and object. Mean mask IoU weights each eligible side-view point once.

| Background | Method | Hits | Rate | Mean mask IoU |
| --- | ---: | ---: | ---: | ---: |
| full | learned | 109/841 | 12.96% | 0.6997 |
| full | auto | 812/841 | 96.55% | 1.0000 |
| full | reference | 812/841 | 96.55% | 1.0000 |
| removed | learned | 110/841 | 13.08% | 0.6941 |
| removed | auto | 773/841 | 91.91% | 1.0000 |
| removed | reference | 773/841 | 91.91% | 1.0000 |
| gap | learned | 171/841 | 20.33% | 0.6458 |
| gap | auto | 690/841 | 82.05% | 1.0000 |
| gap | reference | 690/841 | 82.05% | 1.0000 |
| uniform | learned | 88/626 | 14.06% | 0.6953 |
| uniform | auto | 562/626 | 89.78% | 1.0000 |
| uniform | reference | 562/626 | 89.78% | 1.0000 |
| gradient noise | learned | 224/626 | 35.78% | 0.8189 |
| gradient noise | auto | 541/626 | 86.42% | 0.9986 |
| gradient noise | reference | 541/626 | 86.42% | 1.0000 |
| textured | learned | 44/626 | 7.03% | 0.4430 |
| textured | auto | 44/626 | 7.03% | 0.4430 |
| textured | reference | 553/626 | 88.34% | 1.0000 |

The automatic route matched the reference hit count on the uniform and noisy-gradient challenge. It fell back to learned segmentation on the textured challenge. The error there is dominated by foreground failure. The border model triggered on only two of the 400 new natural photographs. The improved simple-background scores do not imply a similar gain on general photography. The background intervention was introduced after the original RGB check. These comparisons are exploratory and require external replication.

## 4. Scope and protocol

- The 600 training photographs are fixed. Photo labels come from Open Images. The new set was selected by deterministic hash order from previously unused images in the upstream training pool. This is a project holdout, separate from the official benchmark. Prominent vehicles cover at least 20% of the frame. Backgrounds remain intact. Exact image IDs and digests differ across 2,100 photographs. Near duplicates and contextual biases remain possible.
- The scene is classified on one pinned logical processor of an Intel Xeon Platinum 8573C. Each method ran from the same decoded input in randomized order after three warm-ups. The wall clock and process CPU timers include automatic foreground processing, selected detail extraction and requested ambiguity checks. They exclude loading weights, decoding, compilation, explicit view exports and visualization. Other evaluation work ran concurrently. This particularly affected the previous 400-photo cohort, where mean wall time exceeded CPU time by several milliseconds. Use the primary cohort for speed comparisons. Power, FLOPs and energy were not measured.
- The rendering family is shared across training and evaluation. New geometry models used 54 bodies with 36 views each, both intact and missing the assemblies. Distinct seeds prevent identical meshes. The synthetic point, extent and visibility tests do not establish real-world mirror localization, texture recovery, true camera calibration or object motion from a still.
- The older model files are fixed comparison points. No external foundation model was run on this new data. See README.md for implementation choices, training commands, provenance and limitations.
