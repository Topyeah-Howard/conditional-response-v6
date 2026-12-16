# V17 supplement · Can other observations filter noise?

This is an isolated decision experiment using V17's projection costs and local memory as a control. A small learned module checks whether neighbouring measurements support a proposed change. It outputs a recommendation to write or defer. Only the V17 control actually modifies a memory row. This supplement leaves the V17 release intact.

## Repeat

Use Python 3.12 in the extracted directory. The trained relation model and results are included.

~~~bash
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest -v
python experiment.py
python learning.py
python single.py
~~~

To retrain from synthetic observations, run `python train.py` before the evaluation commands. The training script replaces the relation checkpoint and loss log. The frozen V17 dependency is bundled. V17's local write path uses its photometric estimator. The new 40-parameter network learns separately. No end-to-end training of the full vision system was performed.

## How it works

Nine registered patches each yield six timestamped RGB exposures per scan. One target and three other regions often move together in the history. Another group of three follows a different motion. The remaining two vary independently. Region order varies across scenes. Each response comes from V17's fit over 13 inverse-depth hypotheses.

For each neighbour the module computes historical correlation, mean absolute difference and mean squared difference after centering, plus a constant. A shared eight-unit tanh network maps those features to a score. Softmax across neighbours produces weights. Their weighted measured shifts predict the target shift. Training minimizes squared error on a pair of separate scans with the target withheld from the predictor. The target measurement supplies the loss. No real-change or fault labels enter training.

During a forward review the consistency gate uses the same tolerance of 0.85 response units as V17. The main test asks for agreement in two adjacent scans out of four. The single-review check uses one scan. A deferred discrepancy remains unresolved. The network score alone cannot establish what caused it.

For a special sensor fault with constant signed drift b, the forward and mirrored reverse responses obey

    forward = d + b / v
    reverse = d − b / v

Averaging the measured responses cancels this fault if the scene, speed magnitude and sensor drift remain fixed. The reverse comparator uses this explicit geometric assumption. No reverse readings enter the learned forward-only recommendation.

See [Results](TEST_RESULTS.md) for the controls, ambiguity and limitations.
