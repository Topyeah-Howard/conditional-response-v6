# V17 training review experiment

**Question.** Can a reviewer with additional evidence block sensor faults while preserving genuine exceptions, and undo one mistaken update?

## Protocol

The experiment uses 48 simulated measurement records and four prediction-only controls. Each measurement contains eight earlier scans across nine registered regions, a baseline, a forward scan and a mirrored return scan. The forward and return measurements are aligned in sign. The central region's measured forward shift supplies the training target. A separate 32-scene test set contains 16 ordinary joint events and 16 independent movements.

Review decisions in this benchmark were simulated. No human accuracy was measured. In this particular simulation a fixed sensor drift reverses its apparent effect after the return pass. The two-scope policy excludes records with a forward versus reverse disagreement greater than 0.85 response units. It retains consistent observations as cases and trains only on those that also agree with the reference predictor within 0.85. A separate run authorizes the verified exceptions too. The scorer uses the simulator's hidden labels after selection.

## Results

| Policy | Training records | Faults in training | Genuine exceptions recorded | Exceptions in training |
|---|---:|---:|---:|---:|
| Accept all measurements | 48 | 16 | 8 | 8 |
| Reference agreement alone | 32 | 8 | 0 | 0 |
| Two scopes with return evidence | 24 | 0 | 8 | 0 |
| Also train on verified exceptions | 32 | 0 | 8 | 8 |

The extra measurement supplied information absent from the initial view. This does not imply that a human alone can infer the correct cause from identical data. Other sensor faults could affect both directions consistently. Independent movement was verified under this test's assumptions. The system cannot infer its prevalence in the real world.

## Withdrawal

The simulated reviewer mistakenly approved R019. This changed the weight fingerprint. Withdrawing R019 and rebuilding repeated the remaining training sequence, including 17 subsequent examples. The final weight hash matched a separate run that never included R019. The audit histories differed. This is deterministic replay of a small adaptation layer. It is not a general unlearning guarantee.

## What did not improve

Mean absolute error on independent motion was 2.3752 response units for the original model, 2.3751 for the two-scope policy and 2.3739 after training on the eight exceptions. Ordinary joint-motion errors were 0.1435, 0.1436 and 0.1442. The tiny differences do not demonstrate better recognition or generalization. The model predicts a target from its neighbours. Those neighbours may carry too little information about an independently moving part.

Six unit tests cover default isolation, prediction refusal, withdrawal, stale or mismatched reviews, checkpoint recovery and missing reasons. A separate browser check staged, exported, applied and revoked a sample in a temporary checkpoint. The application's default state remains unreviewed.

[Metrics](results/summary.csv) · [Per-record decisions](results/decisions.csv) · [Withdrawal fingerprints](results/withdrawal.json)
