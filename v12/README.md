# Conditional response perception V12

**How much fine computation does a scene need?** V12 allocates a limited number of fine foreground probes per frame. Open [the offline viewer](attention.html) to swap the order of two parked vehicles, then compare frame six. The final input is identical in both orders. [Test results](TEST_RESULTS.md) include the real-photo benchmark, hard transfer test and failure cases.

## Run locally

Use Python 3.12. The models and two synthetic example pictures are included. No camera parameters, class labels, boxes or previous masks are required.

~~~bash
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
python -m unittest -v
python predict.py before.png before.png before.png before.png before.png after.png --multiple --out demo
python predict.py before.png --project --out vehicle
~~~

Provide frames in chronological order. Use `--independent` for unrelated pictures. The default file order defines time. Start a new Attention instance or call reset() at a known cut. Use `--policy adaptive --budget 0.25` to set the maximum fraction of tiles measured at fine precision. Uniform uses the same cap. Coarse and dense force zero and full refinement. Frame size changes reset the state.

Each frame writes a binary mask, a diagnostic image and a JSON trace. Amber marks new measurements, cyan marks the dominant outline. Tile coordinates are zero-based row and column. The optional multiple output retains additional components. The optional V11 projector always receives the dominant mask and requires a vehicle scene for a meaningful interpretation. It reports hypothetical mirror positions and visibility. It does not classify vehicles or know whether a mirror physically exists.

## Algorithm

1. The coarse layer reuses the V6 directional gradient, colour and border-path responses. A logistic gate on local differences and colour repetition selects a render-specific network or a fixed combination of two V6 networks (35% vehicle and 65% mixed). The latter disagree most around some ambiguous targets. The render route has no second opinion. All routes produce foreground scores on a 48 by 48 grid.
2. Resample to 224 by 224. Each of the 256 tiles spans 14 by 14 pixels. For tile i, let U combine proximity to the decision threshold, local score range and inter-model disagreement. Let P be mean foreground support, I = 0.23 + 0.45 × proximity to the main region + 0.32 × P and D be mean absolute RGB change divided by 22, capped at one. Priority is I(U + 0.15 P) + D(0.32 + 0.53 I). If U < 0.24, P > 0.65 and D < 0.15, multiply priority by 0.25. This approximates a confident foreground region without assigning a semantic identity. Change starts at zero for a single image.
3. With a cap of 64 tiles, later frames can request nine plus the count of uncached tiles with D above 0.12, up to the cap. About a tenth of that allocation uses age first, with priority breaking ties. Cached tiles are ineligible until invalidated. Uncertain static regions can receive additional measurements over time. No guaranteed deadline for every tile is claimed.
4. Only selected pixels receive the 39-dimensional fine measurement. Compare eight directions at radii 1, 3, 7, 16 and 36 with continuous colour-distance weighting and foreground support. A small neural network refines those scores. The precision change here is spatial sampling and local evidence. It is independent of the vocabulary matching interval S from earlier experiments.
5. A tile expires at age 12 frames, above the colour drift limit of 2.5 intensity units, or at a coarse score change of 0.055. Low-change frames can skip the coarse pass up to five times, with change measured against the last coarse observation. Large cuts reset state. The cache is image-aligned and has no optical-flow compensation.
6. The default output keeps the connected region with the greatest summed support. The union additionally keeps regions covering at least 0.3% of the grid and carrying at least 9% of the leading mass. This produces a mask without object identities.

## Reproduction

Run in the extracted directory. The per-observation tables and weights support offline auditing.

~~~bash
python summarize.py
python pooled.py
python -m unittest -v
~~~

To repeat training and benchmarks use a separate copy. The following commands replace weights, results and demo files. Restoring the pinned [Open Images V5](https://storage.googleapis.com/openimages/web/download_v5.html) selection requires network access and several GB of disk. The annotation credits belong to the Open Images contributors under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Photographs have individual licences. The package includes IDs and hashes, with no photographs or third-party mask images. The V6 networks and V11 relations projector are frozen inputs. Only the Fourier coefficients needed by this projector are retained in completion.npz.

~~~bash
python restore.py
python render11.py
python train12.py
python bench12.py
python clips.py
python arrival.py
python union_check.py
python summarize.py
python pooled.py
python viewer.py
~~~

Skip train12.py to reproduce results with the shipped weights. The release tests pin those weights and selected benchmark counts. New numerical environments can alter retrained weights and threshold decisions. The optional check_ui.py needs Playwright and Chromium at /usr/bin/chromium. The HTML file works offline without Python.
