# V15 · Continuous conditional response memory

Can a network learn a transferable rule for grouping pixels when its only training target is the colour of a new observation? This small experiment uses a temporal decoder on synthetic lateral camera motion. It includes six trained checkpoints, an example recording, a standalone inspector and the evaluation code.

[Signal inspector](signals.html) · [Evaluation](TEST_RESULTS.md) · [Measurements](results/observations.csv)

## Try the trained system

Open `signals.html` locally. Select a pixel to inspect the mixture of response hypotheses and its predicted location in each observation. The displayed scene uses seed 2000 and the trained models use initialisation 71. The slider changes the displayed input of a fixed prediction. Orange pixels in the error panel indicate target samples without prior visibility, determined only for evaluation.

Run with Python 3.12 in this directory.

~~~bash
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest -v
python infer.py recording.npz --out present.npz
python infer.py recording.npz --target 1.2 --out forecast.npz
~~~

The input NPZ has three arrays. The five uint8 RGB frames have shape (5, height, width, 3). The array named `time` contains five increasing timestamps in seconds. The array named `motion` contains two constant lateral camera velocity components scaled by focal length. For a response of one unit, they give displacement in pixels per second, with apparent image motion in the opposite direction. Use the key `frames` for the images. The supplied example contains no future image or labels. The output contains RGB floats on [0, 1], a continuous response estimate and a local integer group map. The default query time is the last exposure.

## What each token carries

For a target pixel u at time q, a candidate inverse depth d and a constant lateral camera velocity v, the source location in observation i is

    u_i(d) = u + d v (q − t_i).

Each of five temporal tokens contains 56 real values. Thirteen hypotheses each contribute a colour difference against earlier observations, a 3 × 3 local difference, a scaled valid-pair count and a validity flag. The remaining four values describe the time lag, two motion offsets and the observation index. Costs use only the prefix available at that token. The query condition is known throughout. Tokens can be traced back to measured pixels and to the camera model.

For each target pixel a two-block, single-head causal decoder with width 32 learns to combine these measurements. Its last state emits 13 logits. Softmax weights blend the colours sampled along candidate paths. The weighted mean of the grid gives a continuous response estimate in the interval [1, 13]. Camera time and position vary continuously, with a finite hypothesis grid for inverse depth. The architecture uses a shared per-pixel decoder. It does not perform full-image self-attention.

Per-channel training loss is the mean of sqrt((prediction − target)² + 0.00001) on RGB normalized to [0, 1]. The reverse pass and Adam updates are implemented in NumPy. Tests compare directional derivatives in every weight matrix to central finite differences. No class labels, depth maps, instance IDs, visibility masks or foreground masks supervise training. The simulator creates evaluation labels but the training data loader discards them.

## What is stored

* The shared parameters retain a rule learned across recordings. Test inference receives five new observations. It never retrieves training scenes by ID.
* The temporal token states are recomputed per query. No persistent object bank or long-term online update is implemented. Spatial registration and the grid are explicit priors.
* The colour output is constrained to blends of warped samples, with an edge fallback when a candidate projects outside all inputs. It cannot generate arbitrary unseen texture.
* Pixel grouping uses a fixed postprocessor on the estimated response. It smooths the field, finds peaks in its histogram, splits connected components, rejects small fragments and fills remaining gaps by nearest assignment. The network has no object labels. The grouping algorithm and the full-coverage assumption are engineered. A connected component can cut across objects or fragment a single object.

## Repeat the experiments

~~~bash
python train.py
python bench.py
python comparisons.py
python viewer.py
~~~

Training refreshes the six checkpoints and loss log. Evaluation and comparisons update the CSV files. The viewer script rebuilds the example and inspector. The evaluation report records the original run. Timing will vary. Run the commands from this directory. The program uses no external model files or web service.
