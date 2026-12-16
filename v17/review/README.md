# V17 supplement · Reviewing training evidence

An event may be worth remembering even when it provides weak evidence for a general rule. This local prototype gives a reviewer separate control over the case register and adaptation of the 40-parameter V17 relation network. The original V17 release and parent weights remain untouched.

[Review the example](review.html) · [Test report](TEST_RESULTS.md)

## Local workflow

Use Python 3.12 from the extracted directory. Open review.html locally to inspect the bundled example. The expectation displayed in the page always comes from the original reference network. It is advisory. The two measured shifts are derived from opposite camera passes and share the same sign convention.

~~~bash
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest -v
python review.py
~~~

Select a record, enter reviewer initials and a reason, then stage a decision. Export the batch and put decisions.json next to review.py. Previewing or exporting alone changes no weights.

~~~bash
python review.py --apply decisions.json
~~~

Reopen the regenerated review.html before preparing another batch. The default active.npz is the single local checkpoint. It includes the adapted matrices, sample fingerprints, decision history, active cases, training order and intermediate weight hashes. To undo an approval choose Withdraw prior approval on the refreshed page, export a fresh file, and apply it. The software checks the page revision and sample hashes, and rejects the whole batch on an invalid decision. Invalid or old exports cannot be applied to a different revision.

| Choice | Active case | Shared update |
|---|---|---|
| Hold | No | No |
| Keep as a case only | Yes | No |
| Use in relation training | Yes | Yes |
| Exclude or withdraw | No | No |

Every record begins on hold. Forecast rows cannot receive either approval. The case register holds references into observations.json. It does not feed the network automatically. The source catalogue and audit history remain available after exclusion. Withdrawal rebuilds from relation.npz using all remaining training approvals in stable ID order, four gradient steps per record. It affects only this supplement's local checkpoint. It cannot remove data from the original parent, exported copies, or other systems.

## Use the reviewed network

~~~python
import json
from pathlib import Path
from review import read, example, attend
items = json.loads(Path("observations.json").read_text())
review = read(items, Path("active.npz"))
weights, manifest = review.export()
z, neighbours, _ = example(items[0])
prediction = float(attend(weights, z)[0][0] @ neighbours[0])
print(prediction, manifest["model_hash"])
~~~

## Repeat the experiment

Run `python benchmark.py` to regenerate the simulated policy comparison using the supplied features. The benchmark does not modify the reviewer's active checkpoint. Optional `python generate.py` recreates the synthetic data. Use a separate copy for data generation because changing an observation invalidates prior approvals.

The prototype assumes a trusted sensor adapter, trusted reviewers and one local writer. Fingerprints help detect mismatches. They do not authenticate the reviewer, prevent a forged source label or guarantee a true interpretation. The review page shows derived responses. Real deployments would also need access to original observations, calibration records and independent checks.
