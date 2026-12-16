# V14 · Pixel membership from spatial responses

Given one pixel, which other pixels share its spatial response? Which form a plausible visible region with it? This experiment produces separate answers, including the option to leave the pixel unresolved.

[Interactive inspector](groups.html) · [Test report](TEST_RESULTS.md) · [Raw measurements](results/observations.csv)

Open `groups.html` offline. In scene 01, pick an upper panel and toggle **Plane** and **Region**. Scene 02 shows the same environment from a new camera pose. In scene 03 compare **Change**, **Verified** and **Forced**. Scenes 04 and 05 show the same first image with two distinct spatial histories. Compare **Truth** in each. The viewer replays precomputed maps. Its selections only inspect the results.

## Reproduce the example

Use Python 3.12 in this directory. Each command expects a fresh output folder.

~~~bash
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest -v
python run.py map example --out mapped --point 78 62
python run.py query example/query.png --bank mapped/bank.npz --out seen --point 42 57
python run.py query example/query.png --out cold --point 42 57
~~~

The mapping folder contains eight RGB frames, `frames.csv` with t and file, and `motion.csv` with t, vx, vy, vz, wx, wy, wz. Times are increasing seconds on one clock. Linear velocity uses the initial camera axes in metres per second. Angular velocity uses instantaneous body axes in radians per second. Rates must span all exposures. The camera axes point right, down and forward. The example query is absent from the frame list.

The query takes a single RGB image. Its pose, timestamp, depth and masks are withheld. The stored map supplies a camera calibration and scene features. The camera must retain its intrinsics and raster size. The map covers one scene and must share visible texture with the query. Without a map, the CLI provides an appearance partition only. An unresolved registration leaves the spatial maps empty.

`status.json` describes the outcome and coverage. For a registered query, the transform is X_query = R X_reference + t. Each NPY array contains integer group IDs in row, column order. Zero is valid. Negative one means unknown. IDs are local to each representation. An optional point uses zero-based x, y from the top left. Each assigned point produces a binary PNG for its entire set. An unknown point returns a null count and no selection image.

~~~python
import numpy as np
from partition import membership
labels = np.load("seen/region.npy")
mask = membership(labels, 42, 57)
if mask is not None:
    print(mask.sum())
~~~

## The grouping rule

For an assignment g at one level, pixels p and q belong together when g(p) = g(q) and both IDs are valid. This defines an equivalence relation on supported pixels. The unknown value never defines a group. A geometric plane, a visible region and a physical object may all have different boundaries.

1. **Observe.** Integrate camera rates between timestamps. Track RGB features and fit scaled inverse depth and a shared focal length using V13 geometry. Reject tracks that lack depth support. Fit plane candidates from deterministic triples with robust refinement.
2. **Measure.** Write a plane as nᵀX = 1 in the first camera. For a camera centre C(t), camera-to-reference rotation R(t) and calibration K, predict a pixel trajectory by homogeneous projection through H(t) = K R(t)ᵀ [I − C(t)nᵀ] K⁻¹. A continuous camera path defines the response between observed times. Only captured frames provide residual evidence.
3. **Assign.** Compare predicted and measured grey values over 5 × 5 windows. With eight views, use the third smallest residual over seven follow-up frames. Require a good fit and a margin over the next plane for `raw`. Local votes, cost checks and propagation up to five pixels produce `layer`. Morphological opening and connected components separate local islands for `region`. A plane occupying enough of three borders stays together across presumed occlusions. These are explicit scene assumptions. Some assigned pixels inherit local support.
4. **Remember.** Store the reference image, calibration, plane parameters, labels, SIFT descriptors and reconstructed feature locations. A single query uses descriptor correspondences and trimmed perspective pose fitting. Warp each support and resolve overlaps by nearest positive depth. This gives `unchecked`. A colour residual test removes inconsistent assignments to produce the query `region` and `layer`.
5. **Revisit.** The `change` map groups connected contradictions on projected support. Unsupported areas alone do not warrant a change claim. A high-priority region could be inspected from another angle. The code does not control a camera. The optional `forced` map fills gaps by proximity and a dominant border rule. Keep these guesses separate from the checked regions.

No semantic labels or trained weights enter the geometry. The estimator uses priors, tolerances and local regularization. It has no learned vocabulary of everyday objects. It cannot infer a unique 3D scene from an arbitrary still image. It also cannot establish that separate faces form one rigid object or that a moving assembly is indivisible. A useful next experiment would compare alternative groupings under an independent motion of one part, while holding out the future observations used to judge each prediction.

## Rebuild the benchmark and viewer

~~~bash
python bench.py
python change_test.py
python viewer.py
~~~

The first two scripts refresh CSV measurements. The third regenerates the example recording and inspector. The synthetic renderer and scoring code stay outside the inference path. See the test report for limitations and timing scope.
