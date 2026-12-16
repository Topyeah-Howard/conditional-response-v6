# V13 · Spatial structure from motion and time

Can a camera recover structure without a catalogue of objects? This CPU experiment takes an RGB sequence and two auxiliary inputs, observer motion and timestamps. It estimates sparse scene geometry, groups compatible responses and projects the recovered points to a new view. No trained network or class label enters inference. The model assumes perspective geometry, known motion units and a largely static environment.

[Results](TEST_RESULTS.md) · [Offline viewer](space.html) · [Motion data](example/motion.csv) · [Exposure times](example/frames.csv)

Open space.html locally. Compare two disconnected panels on one plane, change the colour assignment, turn the point cloud and double the speed scale. The ninth image is withheld during geometry estimation. The viewer replays precomputed hypotheses. Colours in the panel-ID mode come from the simulator for evaluation.

## Run the example

Use Python 3.12 in the extracted directory.

~~~bash
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest -v
python run.py example --query 1.02 --out prediction
python run.py example --align --query 1.02 --out aligned
~~~

The example includes eight lossless 320 by 224 images with irregular exposure times from 0 to 0.71 seconds. The motion stream covers the query at 1.02 seconds. The ninth image is absent from the example directory. Output goes to observation.json in the chosen directory. Omit --query to recover the observed geometry alone.

## The input contract

* frames.csv has columns t,file. Each row gives the exposure midpoint in seconds and a relative image path. Supply at least four consecutive same-size images with increasing timestamps, fixed intrinsics, negligible distortion and global shutter. The camera uses right, down and forward axes.
* motion.csv has columns t,vx,vy,vz,wx,wy,wz. Each increasing timestamp is in seconds. Linear velocity is in metres per second expressed in the axes of camera zero. Angular velocity is in radians per second expressed in the moving camera frame, with right-handed signs. A calibrated trajectory or odometry system must supply velocities. Raw accelerometer readings and object motion are unsuitable substitutes. The streams may have different sample rates.
* Use a shared clock whenever possible. --align estimates one constant offset in a ±100 ms window. The motion file must cover the whole search window and any requested future time after alignment. A positive offset means the motion timestamps read later than the corresponding frame times. The method cannot correct clock drift, arbitrary jitter, rolling shutter or unknown velocity scale.

## What is computed

1. Piecewise-linear rate interpolation and midpoint integration give camera centers B and camera-to-reference rotations R. Forward and backward Lucas–Kanade checks retain corners tracked across every input frame.
2. For a centered reference pixel (u,v), set a = (u,v,f) and b = f/Z. The predicted centered pixel is the perspective projection of Rᵀ(a − b B), with focal length f. The model assumes a centered principal point, square pixels and zero skew. It searches focal lengths from 0.32 to 3.5 image widths and minimizes a robust reprojection score. The fitted focal length is a hypothesis.
3. Each tracked point must satisfy positive depth and a 1.15 pixel bound on each image axis. For fixed f and motion each bound becomes a linear inequality in b. The estimator intersects these intervals and rejects weak, wide or inconsistent fits. The intervals condition on the selected track, camera and motion. They are neither calibrated confidence intervals nor guarantees about the true scene.
4. Local groups use proximity and compatible depth. A second grouping joins compatible fragments. A third fits planes by testing deterministic point triples. On a plane, b varies affinely with centered normalized image position. Thus a common response can span disconnected fragments. The three groupings are alternatives. None provides persistent identity.
5. Future projection uses the supplied observer trajectory through the requested timestamp and assumes static points. It has no access to future images and cannot predict an unknown camera trajectory.

## Reading the output

SELF_CALIBRATED supplies estimated focal length and optical-axis depth in metres conditional on the motion calibration. RELATIVE_ONLY returns relative depth for lateral motion and roll. In this mode focal length cancels and cannot be recovered. A future query requiring it is rejected. relative_z normalizes depth by an inverse-depth median. beta_min and beta_max bound f/Z. domain, merged and surface are local, merged and plane-consensus group IDs. A negative ID means unassigned. hypotheses stores coefficients in the basis [(u−cx)/cx, (v−cy)/cy, 1]. Pixel positions are zero-based. Query coordinates may lie outside the frame or behind an occluder. The CLI makes no visibility claim.

Other status codes report missing input, insufficient texture or translation, ambiguity or an inconsistent fit. An abstention does not identify its physical cause. This prototype does not supply dense masks, semantic labels, a motion model for independently moving objects or long-term memory.

## Reproduce

~~~bash
python evaluate.py
python clock_check.py
python surface_check.py
python viewer.py
python -m unittest -v
~~~

These commands regenerate the result tables and demonstration in place. Timing varies by CPU and system load. The optional check_ui.py requires Playwright and Chromium at /usr/bin/chromium. spatial.py, sync.py, surfaces.py and run.py contain inference only. simulate.py supplies synthetic observations. The evaluation scripts alone use the simulated geometry for scoring, and viewer.py uses it for comparison displays.
