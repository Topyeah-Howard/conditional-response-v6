# V17 · Selective memory under an attention budget

A discrepancy can attract attention. Only a measured, attended feature may change the active local response. Time alone cannot confirm a change. A prediction never supplies evidence. This prototype isolates the difference between replacing a stale state and accidentally losing unrelated experience.

[Interactive replay](attention.html) · [Evaluation](TEST_RESULTS.md) · [Results by policy](results/summary.csv)

## Try it

Open `attention.html` locally. Choose a region marked Change and switch between Exclude changes and Refocus in round 7. Inspect the timeline and the current response. Then choose a Transient region in the three-round disruption and compare immediate writes, two checks and spaced visits. Names are simulator annotations for inspection.

Use Python 3.12 from this directory. Each example expects an empty output directory.

~~~bash
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest -v
python run.py --case stress --policy spaced --out example
python run.py --case extended --policy three --out longer
~~~

The command writes initial and final local memory snapshots, an event log for all regions and the withheld RGB forecast with and without memory. `Memory.restore` reloads the local state. The package includes the frozen decoder. Run the following to refresh the empirical results and viewer.

~~~bash
python bench.py
python spacing.py
python revisit.py
python viewer.py
~~~

## Architecture

The V15 temporal decoder retained in V16 supplies a frozen visual network. V17 adds an addressable output layer. Its input is a registered region ID, and each row contains 13 inverse-depth logits. The 24 active rows use 312 real numbers. Pending evidence and bookkeeping are separate. Applying a row adds its logits to the decoder's local response logits. The trainable state is restricted to this local layer. The attention policy uses explicit rules.

An observation consists of 24 registered RGB crops and validity flags. Each crop has five source exposures and one measured target at a later time. A single review compares multiple camera positions. Each review round has a distinct stamp. Camera translation is horizontal with known focal-scaled velocity. The first two rounds initialise the example under full attention. Subsequent rounds have a configurable budget.

1. **Screen.** For each available, permitted region, compare six RGB sample points to two earlier exposures at the stored response. Rank by error, pending status, elapsed time since the last check and whether the response is unknown. Elapsed time contributes at most 14.4 score units. Screening has no write access.
2. **Attend.** Spend at most B fine checks per round. Each selected region compares 80 target pixels against colour candidates under 13 possible inverse depths. With horizontal motion and the prescribed crop margin the sampler stays inside the measured patch. The cost E(d) is mean absolute error on measured RGB scaled to [0,1]. Evidence logits are −100 E(d) with their maximum subtracted. This is an exponential weighting of measurement error. The local rule needs no object labels or gradient update to the frozen network.
3. **Confirm.** A first estimate is provisional. Consistent evidence can confirm it. A discrepancy of at least 0.85 response units starts a separate candidate. Further checks must agree with the candidate to within 0.85. Consistent evidence for the active state clears a pending conflict. Flat cost profiles are inconclusive. In the spaced variant a candidate cannot be revisited until at least three stamp units have passed. A new attended measurement is still required.
4. **Replace.** Once the count is reached, the candidate replaces the active row. A provisional row is marked revised. A previously corroborated row is marked superseded. The old values leave active inference. External experiment logs and snapshots are retained for audit. The status describes the history of evidence, without identifying the physical cause.
5. **Read.** A read-only conflict check can bypass a stale row if the median current network response differs by at least 0.9 units. The current forecast then falls back to the frozen network. No read updates stored weights, counters or pending evidence.

## Interface and limits

`attention.Memory.observe` takes a Reading with a scene identifier, round stamp, six increasing exposure times, positive lateral velocity, RGB data shaped (regions,6,height,width,3) and a Boolean availability mask. The simulator uses 12 × 29 crops. Supply a Boolean focus mask to prohibit writes outside an allowed set. A missing readout temporarily prevents observation. A permanently missing region can retain obsolete information indefinitely.

The main comparison assumes stable region correspondence. The revisit check uses texture anchors to reorder perturbed crops and reject ambiguous matches within a supplied scene context. New scene discovery, pixel segmentation and autonomous task selection are outside this experiment. Misregistration can direct a valid observation to the wrong row. No claim about human memory or general visual intelligence follows from this test.

## Follow-up experiments

The [context study](context/README.md) tests when neighbouring responses help distinguish a sensor fault from independent motion. The [review study](review/README.md) separates keeping a case from training on it and tests withdrawal by replay. Both run independently of this memory experiment.

[Evidence and open hypotheses](../docs/MEMORY.md) explains the distinction between the region budget B and representation precision S. The [reproduction guide](../docs/REPRODUCING.md) tracks the initial weights across releases.
