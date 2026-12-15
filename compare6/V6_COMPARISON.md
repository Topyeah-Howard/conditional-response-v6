# V6 vehicle recognition on real photographs

The vehicle model classified **186 of 300 images correctly** in 9.28 ms per image. It processed 7.6 times as many images per second as CLIP ViT-B/32 and used 86.8% less CPU time, but made 83 more errors. The vehicle model missed 74 of 150 vans. CLIP ViT-L/14 classified 294 images correctly.

## Recognition accuracy and speed

| Model | Correct | Accuracy | 95% CI | Bus recall | Van recall | Mean ms | P95 ms | Images/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| V6 vehicle | 186 | 62.00% | 56.4–67.3% | 73.3% | 50.7% | 9.28 | 13.15 | 107.72 |
| V6 mixed (default) | 174 | 58.00% | 52.3–63.4% | 65.3% | 50.7% | 10.47 | 14.01 | 95.51 |
| CLIP ViT-B/32 | 269 | 89.67% | 85.7–92.6% | 100.0% | 79.3% | 70.87 | 97.96 | 14.11 |
| SigLIP B/16 | 285 | 95.00% | 91.9–96.9% | 99.3% | 90.7% | 266.85 | 281.88 | 3.75 |
| SigLIP 2 B/16 | 282 | 94.00% | 90.7–96.2% | 98.7% | 89.3% | 269.61 | 299.29 | 3.71 |
| CLIP ViT-L/14 | 294 | 98.00% | 95.7–99.1% | 99.3% | 96.7% | 1039.52 | 1135.07 | 0.96 |

Both V6 pipelines use a seed 0 foreground model and the same frozen classifier trained on U²-NetP masks. The classifier uses the outer contour and local features. Timing includes segmentation and classification. This experiment omits 3D reconstruction. See the [segmentation study](../v6/README.md) for mask quality and mask-only timing.

## Resource use

| Model | CPU ms/image | CPU s for 300 | Peak MiB | Weights MiB | Latency vs. V6 vehicle |
|---|---:|---:|---:|---:|---:|
| V6 vehicle | 8.89 | 2.67 | 180.0 | 0.138 | 1.00× |
| V6 mixed (default) | 9.34 | 2.80 | 180.1 | 0.138 | 1.13× |
| CLIP ViT-B/32 | 67.55 | 20.27 | 212.0 | 146.505 | 7.63× |
| SigLIP B/16 | 261.82 | 78.55 | 258.2 | 201.201 | 28.74× |
| SigLIP 2 B/16 | 266.30 | 79.89 | 745.7 | 360.481 | 29.04× |
| CLIP ViT-L/14 | 1026.71 | 308.01 | 592.8 | 411.977 | 111.97× |
| V6 vehicle, refitted | 8.89 | 2.67 | 180.3 | 0.145 | 0.96× |
| V6 mixed, refitted | 8.88 | 2.67 | 180.2 | 0.141 | 0.96× |

- The mean and 95th percentile measure elapsed wall time per image. Throughput is the reciprocal of mean latency. Timing starts with decoded RGB and includes model-specific preprocessing and the final decision. Downloads, file reads, decoding, initialization, compilation, warm-up and text encoding are outside the timed region.
- CPU time measures time spent executing the process. Peak resident memory includes the Python interpreter, libraries, model loading and warm-up. File sizes include compressed V6 weights or both ONNX encoders. We did not measure energy, GPU cost or pretraining compute.
- The three dense layers on the 48 × 48 grid perform 16,293,888 multiply-accumulates per image. This count excludes color features, path costs, filtering, contour extraction and tree traversal. Use measured CPU time to compare complete pipelines.

## Does matching the training masks help?

We held each segmentation model fixed and generated masks for the same 200 training photos, 100 per class. Each classifier used 180 extra trees, maximum depth 12 and seed 420. The test images were excluded from fitting. These two diagnostic runs leave the released classifier unchanged.

| Model | Correct | Accuracy | 95% CI | Bus recall | Van recall | Mean ms | P95 ms | Images/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| V6 vehicle, refitted | 189 | 63.00% | 57.4–68.3% | 66.0% | 60.0% | 8.95 | 10.82 | 111.75 |
| V6 mixed, refitted | 190 | 63.33% | 57.7–68.6% | 66.7% | 60.0% | 8.96 | 10.98 | 111.63 |

The net changes were +3 correct predictions for the vehicle model and +16 for the mixed model. Refitting V6 vehicle corrected 48 predictions and introduced 45 errors (paired p = 0.836). Refitting V6 mixed (default) corrected 68 predictions and introduced 52 errors (paired p = 0.171). Neither paired test establishes an improvement at the 5% level.

## Paired errors on identical images

| Model vs. V6 vehicle | Only model correct | Only V6 vehicle correct | Gap in points | Two-sided p |
|---|---:|---:|---:|---:|
| V6 mixed (default) | 44 | 56 | -4.00 | 0.271 |
| CLIP ViT-B/32 | 96 | 13 | +27.67 | 8.3e-17 |
| SigLIP B/16 | 111 | 12 | +33.00 | 3.03e-21 |
| SigLIP 2 B/16 | 101 | 5 | +32.00 | 2.63e-24 |
| CLIP ViT-L/14 | 113 | 5 | +36.00 | 1.1e-27 |
| V6 vehicle, refitted | 48 | 45 | +1.00 | 0.836 |
| V6 mixed, refitted | 68 | 64 | +1.33 | 0.794 |

Every row here uses the original V6 vehicle model as the reference. The gap is the row model's accuracy minus the reference accuracy in percentage points. Two-sided exact McNemar tests use discordant pairs without correction for multiple comparisons. Accuracy intervals use the Wilson method. Earlier experiments examined these images repeatedly, so independent external validation is still needed.

## Scope and protocol

- The [Open Images V5](https://storage.googleapis.com/openimages/web/download_v5.html) subset contains 150 Bus and 150 Van test images with segmentation annotations and a target bounding box covering at least 20% of the frame. The longer image dimension is at most 512 pixels. All methods retain the background and receive no ground-truth mask, label or camera metadata. Labels describe vehicle categories. These results cannot establish service use, open-world accuracy or performance on distant objects.
- [CLIP B/32](https://huggingface.co/Xenova/clip-vit-base-patch32), [CLIP L/14](https://huggingface.co/Xenova/clip-vit-large-patch14), [SigLIP B/16](https://huggingface.co/Xenova/siglip-base-patch16-224) and [SigLIP 2 B/16](https://huggingface.co/onnx-community/siglip2-base-patch16-224-ONNX) use quantized ONNX encoders with 224-pixel inputs. We selected the higher cosine similarity for the fixed prompts “a photo of a bus.” and “a photo of a van.” Pretraining overlap is unknown. No commercial cloud inference services were tested.
- Linux, Python 3.12, Intel Xeon Platinum 8573C. Each model ran in a separate process pinned to one logical CPU, with batch size one, four warm-up calls and one timed call per image. Up to two processes ran on separate cores. Scheduling and contention can affect the results. We did not estimate variation across repeated timing runs.
- [Per-image records](data/), [summary CSV](summary.csv) and [reproduction instructions](README.md) are included. Run `python summarize.py` from this directory to regenerate the report offline.
