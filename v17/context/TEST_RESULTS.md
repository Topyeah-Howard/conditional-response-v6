# Context and temporal confirmation · V17 supplement

A learned relation helped screen a local fault when its usual companions remained stable. It also deferred a genuine independent change and accepted a coordinated fault. The latter examples were constructed to be indistinguishable from their counterparts under one direction of observation.

## Paired simulation

Training used 48 clean scene histories, seeds 12000–12047, with 18 scans each. The evaluation used 64 disjoint seeds 13000–13063. Each seed produced four counterfactual sequences. All four share the same central patch input. The joint and local-fault cases both show four changing patches including the centre. Which neighbours changed is the differentiating evidence.

The table counts proposed writes in 64 scenes per column, except for the local V17 control which measures actual row changes. For that control all four inputs to the reviewed local slot are identical, so its result is reused across cases. Deferral does not count as a write.

| Method | True joint change | Local sensor fault | True independent change | Shared sensor fault |
|---|---:|---:|---:|---:|
| V17 local confirmation | 64 | 64 | 64 | 64 |
| Equal neighbour weights | 0 | 0 | 0 | 0 |
| Learned relations, 2 historical scans | 51 | 0 | 0 | 51 |
| Learned relations, 4 historical scans | 64 | 0 | 0 | 64 |
| Learned relations, 16 historical scans | 64 | 0 | 0 | 64 |
| History permuted across neighbours | 4 | 5 | 5 | 4 |
| Forward and reverse geometric check | 64 | 0 | 64 | 0 |

Training duration was varied with 16 historical scans held fixed. At 0 and 4 optimizer steps the model deferred every joint change and every local fault. At both 32 and 800 steps it supported 64 joint changes and deferred all 64 local faults. This is a single initialization on a small synthetic task. It demonstrates no general threshold for sufficient training.

## Why some errors cannot be learned away

For every seed and all four forward scans, the program checks byte equality of the entire observed field in two pairs. A target moving independently alongside the other group yields the same data as a local drift on a stationary target. A common drift on the target and its usual companions yields the same data as a joint physical change. The two causes require opposite decisions. Even perfect training cannot extract that distinction from identical inputs and the same stored history.

In a balanced mixture of these four cases, any deterministic forward-only binary decision gets exactly half correct. This is a consequence of the paired design. It is not a forecast of accuracy in natural scenes. A system that can defer must report coverage alongside errors. Here the learned gate with 16 scans accepted half the cases and deferred half.

## Can the system skip waiting?

An exploratory follow-up used 32 new seeds 14050–14081 with eight historical scans and one forward review. It supported 32 of 32 joint changes and deferred all 32 local faults. It also deferred all 32 independent changes and supported all 32 shared faults. A review still contains six RGB exposures. This does not establish single-image reasoning.

One additional reverse scan per case separated all four causes in that follow-up under the specified drift model. Time spent observing the same condition could not provide this independent evidence. Reverse motion would fail to cancel a drift that changed sign with the camera or varied unpredictably. The reverse control also consumes more observations.

## Scope

This test presupposes registration, fixed focal-scaled speed, reliable timestamps, recurrent motion relationships and access to eight neighbouring patches. The held-out cases are designed examples of structured sensor error. There are no natural scenes, biological measurements or autonomous camera control. Coherence can inform attention and temporary deferral. Treating all conflicts as noise would systematically suppress novel events.

The package contains the raw decisions, optimization trajectory, paired controls and five unit tests.
