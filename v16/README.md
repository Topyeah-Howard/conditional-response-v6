# V16 · Learning only from observations

A conditional decoder can estimate a view during a sensor blackout. The estimate stays outside the measured history and supplies no training target. When measurements resume, the observer corrects an adaptive network using eligible measured pixels and keeps a frozen copy of the original V15 network.

[Offline inspector](evidence.html) · [Test report](TEST_RESULTS.md) · [State audit](results/invariance.csv)

Open `evidence.html` locally and inspect the dropout at 1.635 seconds. The prediction exists, the measured area is empty and the state fingerprints match. Select the partial reading at 1.821 seconds to see how correction resumes. The evaluation overlay reveals the simulated truth in the viewer alone. The example recording has those hidden bytes removed.

## Run

Use Python 3.12 from the extracted directory. The package includes the initial V15 weights, six adapted weight files, one redacted recording and the measurement logs.

~~~bash
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest -v
python run.py recording.npz --out session --forecast 2.9
~~~

The input NPZ contains uint8 RGB `frames` with shape (N,H,W,3), a Boolean `valid` array (N,H,W), increasing `time` values in seconds and a two-element `motion` vector. It represents constant lateral camera velocity scaled by focal length. For a target at q, the source coordinate at t is u + d × motion × (q − t), with inverse-depth candidate d. A completely false mask represents a blackout. The first five nonempty frames initialise the measured window. Supply a new or empty output folder.

* `observation-*.npz` stores only actual measurements and their validity. Masked values are zeroed. A zero colour alone never establishes validity.
* `expectation-*.npz` stores estimated RGB in [0,1], a predicted response and prior sampling support. The support flag concerns historical coverage. It cannot confirm a new observation.
* `audit.csv` records model choice, error over measured pixels, eligible counts, optimizer steps and SHA-256 fingerprints of the state.
* `state.npz` stores reference and adaptive weights, Adam moments and step, sampling state, camera velocity and the last five measured frames with masks. Forecasts stay out of this checkpoint. To continue the same camera stream use `python run.py later.npz --resume session/state.npz --out continuation` with a later recording and unchanged velocity.

The Python API permits any number of future queries after five observations. This example looks ahead without changing the state.

~~~python
from run import restore
agent = restore("session/state.npz")
before = agent.digest()
guess = agent.expect(3.0)
assert agent.digest() == before
~~~

## Evidence rule

For a pixel u, the loss mask is M(u) = V(u) × S(u). V means that the new sensor supplied a valid measurement. S means that at least one of 13 candidate projections has two or more raster samples with valid interpolation footprints in the measured history. S tests availability, without certifying a correct match. An observed pixel with insufficient support stays in the history for later use. It contributes no immediate gradient.

The adaptive decoder minimises mean sqrt((predicted RGB − measured RGB)² + 0.00001) per channel on samples drawn only from M. Each eligible frame triggers eight Adam steps of 192 samples at learning rate 0.00045. Empty eligibility skips the optimizer entirely, including momentum. Empty readouts also skip the history, sampler and model state. The frozen decoder remains unchanged. Changing a prediction object cannot supply a measurement to `observe`.

The sensor adapter is trusted. A caller that deliberately relabels fabricated bytes as measured defeats that trust boundary. The validity mask encodes readout availability. It does not automatically segment a real occluder. An occluder's visible surface can supply RGB evidence while the hidden surface has no direct measurement. Updating shared weights may change future estimates in unmeasured regions. It never changes those regions into observed facts.

## Choosing a network

The default Observer compares the two networks using the most recent measured frame as a check. The four preceding frames provide the evidence, with an empty, fully masked slot inserted in the longest time gap to preserve input shape. At most 512 eligible pixels are compared. The adaptive model is used if at least 64 qualify and it improves RGB error by more than 0.10 on a 0–255 scale. The choice is recomputed on demand. It creates no new evidence or gradient. The adaptive branch may have trained on this past frame, so this is a heuristic. The subsequent forecast is evaluated before its target is received.

The gate protects the system's output by retaining a reference network. The adaptive branch can still forget. Reference and online checkpoints coexist. No automatic promotion of forecasts or permanent overwriting of the original weights occurs.

## Reproduce

~~~bash
python bench.py
python stress.py
python audit.py
python viewer.py
~~~

Run in order. The benchmark refreshes the adapted network weights and per-event CSVs. The stress test uses the saved weights on intermediate depth ranges. The audit compares two training trajectories with different missing bytes and forecast calls. The viewer script rebuilds the standalone inspector and recording. Timing varies by host. See the English report for scope, results and remaining limitations.
