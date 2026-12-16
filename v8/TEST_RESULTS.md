# V8 · Selective local refinement

V8 first reads a small image, then uses a foreground estimate and nine low-resolution previews if needed. Only selected windows receive detailed processing. The 600 training photographs match the V7 classification training set. No evaluation image was used to fit the policy.

**Read the fresh test separately.** The original test and previous validation sets were examined during earlier work. The final 100 images were reserved for this release. Each group has equal numbers of Bus and Van photographs. A pooled result describes these particular 500 images and does not serve as independent validation.

The first-choice comparison is a forced binary task. A separate verdict permits two plausible labels or an unresolved result. The local descriptor measures directional texture and contrast. The windows have geometric names and no part-level human labels.

## All three groups, descriptive only (500 photographs)

| Method | Correct | First choice | Bus recall | Van recall | Mean ms | P95 ms | CPU ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| V7 adaptive | 410 | 82.00% | 82.0% | 82.0% | 16.97 | 29.15 | 16.94 |
| V7 fixed S=8 | 400 | 80.00% | 78.4% | 81.6% | 9.45 | 13.05 | 9.44 |
| V8 whole thumbnail | 370 | 74.00% | 68.0% | 80.0% | 1.24 | 1.65 | 1.24 |
| V8 previews only | 394 | 78.80% | 76.0% | 81.6% | 10.42 | 13.71 | 10.41 |
| V8 fixed three | 415 | 83.00% | 80.8% | 85.2% | 13.29 | 17.46 | 13.28 |
| V8 ranked three | 415 | 83.00% | 81.2% | 84.8% | 13.30 | 17.00 | 13.29 |
| V8 ranked six | 421 | 84.20% | 83.6% | 84.8% | 16.17 | 21.64 | 16.16 |
| V8 all nine | 422 | 84.40% | 84.0% | 84.8% | 18.94 | 25.32 | 18.91 |
| V8 fast | 417 | 83.40% | 82.4% | 84.4% | 9.67 | 19.09 | 9.67 |
| V8 adaptive | 421 | 84.20% | 83.6% | 84.8% | 12.94 | 19.10 | 12.93 |

Relative to V7, V8 adaptive corrected 35 images and introduced 24 errors (paired p = 0.193). Mean latency fell by 23.7%. The Wilson 95% accuracy interval for V8 adaptive is 80.7% to 87.1%.

V8 adaptive processed an average of 2.80 detailed windows, covering 34.2% of the proposed region after accounting for overlap. It processed zero, three and six windows on 253, 28 and 219 images respectively. On the 247 images with fine processing, the mean union covered 69.2% of the proposed region.

V8 adaptive made 433 single-label decisions (372 correct), returned overlap 44 times and left 23 unresolved. Geometry was checked on 78 images. The table includes every first choice, even for uncertain decisions.

| Paired replay | Corrected | Introduced | Two-sided p |
|---|---:|---:|
| V8 adaptive vs. early exits kept, no fine windows | 36 | 9 | 6.57e-05 |
| V8 adaptive vs. same window count, static order | 5 | 3 | 0.727 |
| V8 fast vs. early exits kept, no fine windows | 32 | 9 | 0.000431 |
| V8 fast vs. same window count, static order | 5 | 3 | 0.727 |

## Original test (300 photographs)

| Method | Correct | First choice | Bus recall | Van recall | Mean ms | P95 ms | CPU ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| V7 adaptive | 246 | 82.00% | 79.3% | 84.7% | 16.89 | 26.21 | 16.86 |
| V7 fixed S=8 | 236 | 78.67% | 74.0% | 83.3% | 9.21 | 11.35 | 9.20 |
| V8 whole thumbnail | 228 | 76.00% | 70.0% | 82.0% | 1.19 | 1.41 | 1.19 |
| V8 previews only | 242 | 80.67% | 76.7% | 84.7% | 10.21 | 12.00 | 10.20 |
| V8 fixed three | 250 | 83.33% | 80.0% | 86.7% | 12.94 | 15.31 | 12.94 |
| V8 ranked three | 251 | 83.67% | 80.7% | 86.7% | 12.90 | 14.49 | 12.89 |
| V8 ranked six | 257 | 85.67% | 84.0% | 87.3% | 15.77 | 18.40 | 15.76 |
| V8 all nine | 259 | 86.33% | 84.0% | 88.7% | 18.39 | 22.19 | 18.37 |
| V8 fast | 254 | 84.67% | 82.0% | 87.3% | 8.99 | 17.69 | 8.99 |
| V8 adaptive | 257 | 85.67% | 84.0% | 87.3% | 12.54 | 17.98 | 12.53 |

Relative to V7, V8 adaptive corrected 24 images and introduced 13 errors (paired p = 0.0989). Mean latency fell by 25.7%. The Wilson 95% accuracy interval for V8 adaptive is 81.2% to 89.2%.

V8 adaptive processed an average of 2.74 detailed windows, covering 33.5% of the proposed region after accounting for overlap. It processed zero, three and six windows on 156, 14 and 130 images respectively. On the 144 images with fine processing, the mean union covered 69.7% of the proposed region.

V8 adaptive made 261 single-label decisions (226 correct), returned overlap 25 times and left 14 unresolved. Geometry was checked on 44 images. The table includes every first choice, even for uncertain decisions.

| Paired replay | Corrected | Introduced | Two-sided p |
|---|---:|---:|
| V8 adaptive vs. early exits kept, no fine windows | 19 | 4 | 0.0026 |
| V8 adaptive vs. same window count, static order | 2 | 2 | 1 |
| V8 fast vs. early exits kept, no fine windows | 17 | 4 | 0.0072 |
| V8 fast vs. same window count, static order | 2 | 2 | 1 |

## Previous validation (100 photographs)

| Method | Correct | First choice | Bus recall | Van recall | Mean ms | P95 ms | CPU ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| V7 adaptive | 83 | 83.00% | 88.0% | 78.0% | 17.15 | 33.76 | 17.12 |
| V7 fixed S=8 | 84 | 84.00% | 88.0% | 80.0% | 10.20 | 16.41 | 10.20 |
| V8 whole thumbnail | 72 | 72.00% | 66.0% | 78.0% | 1.38 | 3.25 | 1.38 |
| V8 previews only | 80 | 80.00% | 82.0% | 78.0% | 10.86 | 14.86 | 10.86 |
| V8 fixed three | 81 | 81.00% | 80.0% | 82.0% | 14.06 | 17.88 | 14.05 |
| V8 ranked three | 82 | 82.00% | 82.0% | 82.0% | 14.33 | 22.03 | 14.31 |
| V8 ranked six | 84 | 84.00% | 88.0% | 80.0% | 16.87 | 22.49 | 16.87 |
| V8 all nine | 83 | 83.00% | 88.0% | 78.0% | 20.18 | 26.28 | 20.14 |
| V8 fast | 84 | 84.00% | 88.0% | 80.0% | 10.29 | 20.62 | 10.29 |
| V8 adaptive | 84 | 84.00% | 88.0% | 80.0% | 12.77 | 19.94 | 12.76 |

Relative to V7, V8 adaptive corrected 6 images and introduced 5 errors (paired p = 1). Mean latency fell by 25.5%. The Wilson 95% accuracy interval for V8 adaptive is 75.6% to 89.9%.

V8 adaptive processed an average of 2.46 detailed windows, covering 30.2% of the proposed region after accounting for overlap. It processed zero, three and six windows on 55, 8 and 37 images respectively. On the 45 images with fine processing, the mean union covered 67.1% of the proposed region.

V8 adaptive made 88 single-label decisions (75 correct), returned overlap 10 times and left 2 unresolved. Geometry was checked on 15 images. The table includes every first choice, even for uncertain decisions.

| Paired replay | Corrected | Introduced | Two-sided p |
|---|---:|---:|
| V8 adaptive vs. early exits kept, no fine windows | 6 | 2 | 0.289 |
| V8 adaptive vs. same window count, static order | 1 | 0 | 1 |
| V8 fast vs. early exits kept, no fine windows | 6 | 2 | 0.289 |
| V8 fast vs. same window count, static order | 1 | 0 | 1 |

## Fresh test (100 photographs)

| Method | Correct | First choice | Bus recall | Van recall | Mean ms | P95 ms | CPU ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| V7 adaptive | 81 | 81.00% | 84.0% | 78.0% | 17.01 | 29.80 | 16.99 |
| V7 fixed S=8 | 80 | 80.00% | 82.0% | 78.0% | 9.43 | 14.51 | 9.42 |
| V8 whole thumbnail | 70 | 70.00% | 64.0% | 76.0% | 1.26 | 2.11 | 1.26 |
| V8 previews only | 72 | 72.00% | 68.0% | 76.0% | 10.63 | 15.06 | 10.62 |
| V8 fixed three | 84 | 84.00% | 84.0% | 84.0% | 13.57 | 19.47 | 13.56 |
| V8 ranked three | 82 | 82.00% | 82.0% | 82.0% | 13.48 | 18.81 | 13.43 |
| V8 ranked six | 80 | 80.00% | 78.0% | 82.0% | 16.68 | 24.67 | 16.67 |
| V8 all nine | 80 | 80.00% | 80.0% | 80.0% | 19.33 | 27.22 | 19.28 |
| V8 fast | 79 | 79.00% | 78.0% | 80.0% | 11.10 | 21.98 | 11.10 |
| V8 adaptive | 80 | 80.00% | 78.0% | 82.0% | 14.30 | 24.70 | 14.29 |

Relative to V7, V8 adaptive corrected 5 images and introduced 6 errors (paired p = 1). Mean latency fell by 15.9%. The Wilson 95% accuracy interval for V8 adaptive is 71.1% to 86.7%.

V8 adaptive processed an average of 3.30 detailed windows, covering 40.3% of the proposed region after accounting for overlap. It processed zero, three and six windows on 42, 6 and 52 images respectively. On the 58 images with fine processing, the mean union covered 69.6% of the proposed region.

V8 adaptive made 84 single-label decisions (71 correct), returned overlap 9 times and left 7 unresolved. Geometry was checked on 19 images. The table includes every first choice, even for uncertain decisions.

| Paired replay | Corrected | Introduced | Two-sided p |
|---|---:|---:|
| V8 adaptive vs. early exits kept, no fine windows | 11 | 3 | 0.0574 |
| V8 adaptive vs. same window count, static order | 2 | 1 | 1 |
| V8 fast vs. early exits kept, no fine windows | 9 | 3 | 0.146 |
| V8 fast vs. same window count, static order | 2 | 1 | 1 |

## How to interpret the controls

The preview replay keeps the exact same early exits. For images routed to fine windows it substitutes the preview decision. The static replay spends the same number of windows per image and uses the same combination weights. It replaces only their order with the training prior, breaking ties in row-major order. Both are retrospective controls. Neither is a claim about an independently optimized alternative. The fixed-three comparison in the main tables uses a separately fitted combination head.

Each image was measured once per method, in randomized order, on one logical Intel Xeon Platinum 8573C CPU after warm-up. Timings include feature extraction, any segmentation and geometric checks, and the decision. They exclude file I/O, image decoding, model initialization and visualization. CPU execution time is a resource proxy. No energy measurements were taken. The V7 timing here is from the same run.

Paired p-values use two-sided exact McNemar tests without multiple-comparison correction. Near duplicates, contextual correlations and sampling biases can remain. See [method and reproduction](README.md), [per-group metrics](results/summary.csv), [window counts](results/zones.csv) and [paired controls](results/controls.csv).
