# When should an observation change memory?

A frame can establish what a camera recorded. A sequence can support a particular motion estimate. Inferring a physical law from that sequence requires additional assumptions about the scene and the recording process. Keeping these claims separate makes it possible to learn from a surprising event without teaching every future prediction to follow it.

[Experiment history](../EXPERIMENTS.md) · [Run the examples](REPRODUCING.md)

## What the code implements

| Decision | Evidence used | Remaining failure mode |
|---|---|---|
| [V14 · Assign a pixel](../v14/TEST_RESULTS.md) | Spatial correspondence with a stored scene and local appearance | A surface can span several objects. A new occluder may have no match. |
| [V15 · Predict a later view](../v15/TEST_RESULTS.md) | A decoder combines measured colour differences across five times and thirteen candidate responses | Hidden surfaces have no direct colour evidence. |
| [V16 · Correct a forecast](../v16/TEST_RESULTS.md) | Eligible measured pixels can update adaptive weights. A frozen reference remains available. | A valid sensor reading can still be systematically biased. |
| [V17 · Replace a local response](../v17/TEST_RESULTS.md) | An attended region receives a fine check. Repeated agreement can replace its active row. | An ignored region can retain an obsolete response. A sufficiently long disturbance can pass repeated checks. |
| [Context · Defer a doubtful change](../v17/context/TEST_RESULTS.md) | Neighbouring measurements support a prediction. A return pass supplies another observation. | Independent movement can disagree with the neighbourhood for a legitimate reason. |
| [Review · Approve, retain or withdraw](../v17/review/TEST_RESULTS.md) | A reviewer can keep a case, permit training or withdraw a prior decision. | Replay covers only this local adaptation. Its reliability depends on the source and reviewer. |

These experiments run separately. The context network makes recommendations. The review tool adapts a copy of that network. Neither automatically changes V17's active memory. The V17 simulator supplies region correspondences for its main test. Learning to discover and track those regions in arbitrary video remains open.

### Attention, precision and forgetting

The proposed precision parameter **S** controls the level of detail retained in a representation. A category could have a useful interval of S values where examples still match each other and near neighbours from other classes separate. A test would sweep S on a validation set and report both within-class rejection and outside-class acceptance on unseen instances, keeping ambiguous cases visible.

The V17 budget **B** counts how many regions receive a fine check in one round. Increasing B can change which observations enter memory. It does not change the number of inverse-depth candidates. The present experiments do not identify an optimal S interval from a value of B.

In V17, replacing a row removes its old value from active inference. Earlier snapshots remain in the experiment log. In the review supplement, withdrawing a training approval rebuilds local weights from the parent and the remaining approvals. These operations have different effects and separate audit trails.

## Research hypothesis · A conflict may appear only during reasoning

A viewer who has repeatedly seen stylized high-speed movement might anticipate a similar continuation while also knowing that motion through air requires energy. The two expectations can lead to different answers when the task changes from predicting the next frame to estimating the power needed for that motion. This is a hypothesis about context-dependent retrieval. The current experiments did not test film exposure, human cognition or physical reasoning.

For example, a simplified drag model gives

    D = ½ ρ Cd A v_rel²

Here ρ is air density, Cd is the drag coefficient, A is reference area and v_rel is speed relative to the air. In still air at constant speed v, the power needed to overcome drag is Dv. Holding ρ, Cd and A fixed, doubling speed multiplies that power by eight. At high speeds Cd may change. A clip alone may leave scale, playback rate, propulsion and environmental conditions unknown. Constant image velocity cannot establish zero drag.

A future system could retain the observed sequence, the source of the recording and the conditions under which the inferred response applies. A query about screen motion could use the sequence directly. A query about required power would also retrieve relevant physical constraints. Missing quantities should yield a conditional answer or an explicit gap. Repeated views of the same clip should count as one source of physical evidence.

### A proposed controlled test

1. Generate paired trajectories with matched visible prefixes. In one branch simulate known drag and a fixed power budget. In the other use a scripted continuation. Hold out entire trajectories and object identities during training.
2. Vary exposure frequency independently of source reliability. Include repeated copies of one clip, independent measurements and trials with source information withheld.
3. Ask for a continuation, then ask whether that motion is physically consistent with the supplied parameters. Include underdetermined trials where the correct response is to request missing evidence.
4. Compare unconditional updates, case-only retention and updates restricted to verified physical measurements. Give each policy the same observation and attention budgets.
5. Report forecast error, incorrect physical conclusions, abstention coverage and erroneous memory updates separately. Check whether repeating a clip changes the physical answer when independent evidence stays fixed.

The prediction is that case retention can improve continuation of familiar sequences while keeping physical judgments stable. If both judgments change together under repeated exposure, or if retained cases provide no forecast benefit, the proposed separation needs revision.
