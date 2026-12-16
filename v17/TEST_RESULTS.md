# V17 evaluation · Attention, correction and replacement

**Result.** In the standard simulation, a three-region budget recovered 128 persistent changes and corrected 96 misleading initial readings across 32 scenes. Excluding the change sites prevented all 128 replacements. With attention restored in round 7, none were replaced in that round, 84 had been replaced by round 8, and all 128 by round 10. The first six rounds supplied no hidden confirmations. This is a controlled intervention on the write policy.

## Design

Seeds 8100–8131 were tested in two paired conditions with ten policies. Each scene has 24 registered planar regions with independent textures. Four change permanently, three have misleading initial measurements, four suffer transient interference, two change outside subsequent sensor coverage and eleven are stable. The initial calibration error is simulated by an incorrect apparent displacement. The system sees RGB, validity, motion and timestamps. The exclusion and refocus interventions deliberately use known change sites. Other schedules receive no event labels.

Two initial observations establish memory, with the second withheld for six provisional regions. Twelve subsequent rounds include one full blackout. Twenty-two regions are visible in each of eleven active rounds. A final exposure sequence is held out. The active response counts as recovered if a replacement occurred and the final error is below 0.65 inverse-depth units. A transient write counts even when corrected later. The 32 scenes are repeated across policies. Trial rows are paired comparisons.

## Standard condition

Persistent changes span 4.6 response units. Interference lasts one round. The table counts all fine checks over a scene's twelve rounds. MAE uses only the 22 regions observable after initialisation.

| Schedule | Checks | Recovered changes | Corrected errors | Transient sites ever rewritten | Response MAE |
|---|---:|---:|---:|---:|---:|
| No updates | 0 | 0% | 0% | 0% | 1.525 |
| Priority, one per round | 11 | 67.97% | 61.46% | 0% | 0.593 |
| Oldest first, three | 33 | 29.69% | 100% | 0% | 0.670 |
| Priority, three | 33 | 100% | 100% | 0% | 0.096 |
| Priority, six | 66 | 100% | 100% | 0% | 0.095 |
| All available | 242 | 100% | 100% | 0% | 0.095 |
| Priority, three, immediate writes | 33 | 100% | 100% | 42.97% | 0.094 |

Prioritising three regions used 86.36% fewer fine checks than full review. Mean measured observation time was 5.34 versus 40.19 ms per round on this host, including screening and local updates but excluding simulation, forecast generation, state hashing and scoring. The count reduction does not imply an equivalent reduction in total application cost.

Across both conditions, 151,232 region-round comparisons outside fine attention preserved the exact local state fingerprint, including pending evidence and timestamps. This counts repeated policies and missing regions. The invariant is enforced by the design. No blocked region was updated. Its old response could therefore be wrong.

## Interference lasting several rounds

In the main stress condition persistent changes shrink to 1.2 units, noise increases and interference lasts three rounds. The default two-check policy transiently overwrote 56.25% of affected sites. Requiring four checks reduced that figure to zero but recovered only 77.34% of persistent changes. All default transient errors had cleared by the end. Final accuracy alone would miss those episodes.

A follow-up used 32 separate seeds 9300–9331. All three policies spent 33 checks. Spacing was designed after seeing the main stress result.

| Disruption duration | Confirmation rule | Persistent changes recovered | Transient sites ever rewritten |
|---|---|---:|---:|
| Three rounds | Two checks | 100% | 60.16% |
| Three rounds | Four checks | 83.59% | 0% |
| Three rounds | Two checks at least three rounds apart | 100% | 0% |
| Six rounds including blackout | Two checks | 98.44% | 100% |
| Six rounds including blackout | Four checks | 28.91% | 22.66% |
| Six rounds including blackout | Two checks at least three rounds apart | 98.44% | 100% |

A disturbance that outlasts the delay can still be mistaken for a new state. The three-round gap is a tested choice for this simulation. The evidence does not establish a universal threshold.

## Returning to previously hidden regions

In a separate check on seeds 9100–9123, the simulator shuffled crops and added noise and brightness offsets. A texture descriptor using 16 RGB positions per region matched all 5,808 available crops to their original slots. No match was accepted among 576 unrelated crop opportunities. This task uses stable synthetic texture anchors and does not measure general scene recognition.

On regions that changed while invisible, applying stale memory on return produced RGB MAE 10.32 on a 0–255 scale. Temporarily bypassing a conflicting row gave 4.66, equal to the frozen decoder. Over all regions the corresponding values were 5.25 unguarded, 4.78 guarded and 4.81 for the decoder alone. The read did not change the memory fingerprint. The main budget table concerns stored responses, not semantic classification or pixel-level segmentation.

[Main means](results/summary.csv) · [Scene rows](results/trials.csv) · [Timeline](results/events.csv) · [Spacing study](results/spacing_summary.csv) · [Revisits](results/revisit.csv)
