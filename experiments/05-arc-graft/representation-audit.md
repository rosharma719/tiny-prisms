# ARC representation and decoding audit

The first graft compressed the entire query span to one vector at each of four native recurrent exits. This audit tests which grid information can be read from those vectors, which can be read from ordered token states, and whether frozen Qwen can turn either representation into an exact grid. It reuses the [first pilot](pilot.md) and its frozen family split. The [native decoding follow-up](native-decoding-audit.md) tests a controlled output format and reconstructs the donor's own readout. [Experiment runner](../../atlas/glass/arc_representation.py)

## Design

### Native-state readout

Run the released six-loop mdlARC and record prompt states at loops 1, 2, 4 and 6. Prompt capture contains the query input and demonstrations, with the query answer removed before native encoding. Compare the existing boundary-and-mean pooling rule against ordered query tokens and the full demonstration-plus-query sequence. The full-token early- and late-exit arms each use a single exit with the same readout architecture. Randomizing the recurrent blocks preserves the surrounding pretrained stem and the model shape. The different-family shuffle keeps the same evaluation panel and uses the fitted readout unchanged.

The direct readout projects the frozen memory to width 64 and attends to it from learned grid coordinates. It predicts height and width independently. Output-grid exactness uses those predicted dimensions. Mean per-query cell accuracy is also scored on the gold rectangle so color recovery is measurable even when the readout predicts the wrong dimensions. The primary probe fits 48 training families and evaluates 12 exposed public ARC-AGI-2 queries and 20 screened ARC-Mini queries. The main readouts share the same fitting set and 128-update budget, with fitting and evaluation separated by family. A follow-up appends sinusoidal features of the donor's three native position IDs to each preserved token so the shallow readout has explicit access to position. These are supervised recovery tests at a specified probe capacity, so a low score can reflect either the representation or the probe's limitations.

A matched-completion comparison uses only cases with an archived free-running donor grid. It compares prompt-only features, the first quarter of the generated suffix, and the full suffix with the stop token removed. The suffix states come from replaying the donor's own generated grid in the native causal model. The gold grid is only a fitting label or scoring target. Completion-state results measure recoverability after the donor has generated part or all of its answer. The states can carry information about already-emitted cells. The completion analysis fits and scores the same cases across its three conditions.

### Recipient controls and structured grafts

The correct-grid oracle uses the exact same suggestion cue as the original solver-tool condition with the true grid supplied. A separate prompt explicitly asks Qwen to copy the supplied grid. Both score free generation with the ARC formatter on the same ten cases and 160-token cap. These are output controls with the solution supplied.

The trained Qwen comparisons freeze both checkpoints. All graft arms use float32 Qwen weights after an initial bfloat16 fit hit non-finite gradients. The correct-grid oracle uses the original pilot precision, bfloat16. They fit on the same eight examples as the original pilot in the same order, with two passes. The four-slot pooled arm and the 32-slot repeated-pooled arm share the same projector as the 32-slot spatial arm. The latter picks eight ordered positions across the query span at each of the four exits. Short queries may repeat positions under that fixed slot count. The randomized spatial arm uses the identical interface with the randomized core. A learned resampler uses 32 queries and four attention heads over all native prompt tokens, with a trainable projection to the Qwen embedding shell. The resampler has a different parameter count. The shuffle evaluates matched versus different-family native states using the same trained adapters. The textual Qwen prompt itself is unchanged.

## Correct-grid oracle results

| Prompt | Exposed grid exact | Screened grid exact | Mean answer NLL | Valid, terminated grids |
| --- | ---: | ---: | ---: | ---: |
| Original suggestion cue, with gold grid | 0/4 | 2/6 | 0.126 | 10/10 |
| Explicit copy prompt, with gold grid | 1/4 | 0/6 | 0.229 | 10/10 |

With the original cue, six outputs had the right dimensions, including the two exact grids. With the explicit copy prompt, nine outputs contained exactly the correct first row and then terminated. The remaining output reproduced its full grid. Ignoring row separators recovered zero additional solutions under either prompt. The recipient can therefore lose most of the solution after the entire answer has already been supplied. This result depends on the prompt and the frozen decoder's stopping behavior.

## Direct grid readout results

The table gives the mean of per-query cell accuracies when the true dimensions are supplied for scoring. The exact dimensions column counts the separate free shape predictions. All prompt-only arms scored zero exact complete grids on the evaluation panels. The extraction reproduced the archived pooled inputs exactly on all 22 cached pilot cases. Extracting both cores' prompt states and replaying the available generated suffixes took 443 seconds on local MPS.

| Prompt memory | Exposed cell accuracy | Exposed exact dimensions | Screened cell accuracy | Screened exact dimensions |
| --- | ---: | ---: | ---: | ---: |
| Pooled, loops 1/2/4/6 | 30.4% | 3/12 | 45.8% | 0/20 |
| Pooled, shuffled puzzle | 16.9% | 0/12 | 42.4% | 0/20 |
| Ordered query tokens | 30.2% | 3/12 | 40.2% | 1/20 |
| Query tokens with native position tags | 31.7% | 3/12 | 43.6% | 1/20 |
| Full ordered prompt | 28.9% | 3/12 | 40.7% | 1/20 |
| Full prompt with native position tags | 28.2% | 3/12 | 43.9% | 0/20 |
| Full prompt, shuffled puzzle | 23.7% | 0/12 | 33.9% | 0/20 |
| Full prompt, loop 1 only | 30.3% | 0/12 | 43.7% | 1/20 |
| Full prompt, loop 6 only | 29.4% | 2/12 | 42.5% | 0/20 |
| Full prompt, randomized core | 24.6% | 0/12 | 45.1% | 1/20 |
| Always predict the fitting set's most frequent color | 29.2% | — | 50.8% | — |

Matching the puzzle improved cell recovery over the shuffle for both the pooled and full-prompt readouts. The screened scores still fell below the most-frequent-color baseline. Keeping the full sequence gave no advantage over pooling with this probe. The late exit gave no consistent advantage over the early exit. Most readouts also reconstructed zero of the 48 fitting grids exactly, so the result leaves the capacity and fit of the probe itself in question.

| Memory on the native completion subset | Exposed cell accuracy (11) | Screened cell accuracy (18) | Free exact grids |
| --- | ---: | ---: | ---: |
| Full prompt, same fitting and evaluation cases | 23.5% | 42.6% | 0/29 |
| First quarter of the generated suffix | 28.9% | 36.5% | 0/29 |
| Full generated suffix | 28.4% | 44.6% | 0/29 |

The native donor solved 21/29 on these cases. The direct reconstruction probe fitted on 12 completed training cases reconstructed 10/12 prompts and 8/12 full suffixes on those same fitting cases, then zero held-out grids with either input. The two full memories therefore gave different in-sample fit and color recovery but the same exact outcome on the held-out families.

As a coordinate-aligned control, a separate ridge probe used the donor's emitted grid dimensions and queried the native recurrent state immediately before or after each emitted color. It fitted to the donor's emitted colors on the same 12 training cases and scored the 29 evaluation cases. This control uses the decoder's emitted layout and is an offline test of color recovery.

| Recurrent state | Mean emitted-color accuracy | Exact reproduction of emitted grid |
| --- | ---: | ---: |
| Loop 1 before the color | 36.5% | 0/29 |
| Loop 1 after the color | 48.6% | 2/29 |
| Loop 6 before the color | 43.5% | 0/29 |
| Loop 6 after the color | 48.7% | 1/29 |

Late pre-emission states carried more recoverable color information than early pre-emission states under this fit. The small probe still could not recover the sequence of emitted colors from these states, even with the emitted layout supplied. These controls bound recovery by the tested readouts. Stronger readouts could recover information that these probes missed.

## Structured graft results

| Qwen prefix | Exposed grid exact | Screened grid exact | Valid grids | Mean answer NLL |
| --- | ---: | ---: | ---: | ---: |
| Four pooled slots | 0/4 | 0/6 | 10/10 | 0.712 |
| Four pooled slots, shuffled puzzle | 0/4 | 0/6 | 10/10 | 0.724 |
| 32 slots with repeated pooled states | 0/4 | 1/6 | 10/10 | 0.652 |
| 32 spatial slots | 0/4 | 0/6 | 9/10 | 0.636 |
| 32 spatial slots, shuffled puzzle | 0/4 | 1/6 | 10/10 | 0.647 |
| 32 spatial slots, randomized core | 0/4 | 0/6 | 8/10 | 0.763 |
| 32 learned resampler slots | 0/4 | 0/6 | 6/10 | 0.590 |
| 32 learned resampler slots, shuffled puzzle | 0/4 | 0/6 | 6/10 | 0.596 |

The spatial interface lowered answer-token NLL compared with the pooled, repeated-pooled, and randomized spatial arms. The correct-puzzle and shuffled spatial arms differed by 0.011 nats per answer token. The shuffled spatial arm and repeated-pooled arm solved the same screened case. The corresponding matched spatial arm missed it. This pattern supports a difference in likelihood and leaves the isolated exact solve unattributed to matched token-level information.

The resampler with matched states had the lowest answer NLL among the grafts. It yielded six valid grids, three capped attempts, and zero exact solutions. Its shuffle changed mean NLL by 0.006 nats per answer token and reproduced the same validity and exact counts. The resampler used 550,848 trainable parameters versus 396,480 in the shared projector arms.

## Interpretation

The clearest localization result is on the output side. Supplying a correct grid still led to frequent truncation or incorrect cells. The compact supervised probes could recover some puzzle-specific cell information but put pooled, token-preserving, and generated-suffix memories at the same held-out exact-grid floor. Lower Qwen answer loss under the structured interfaces did not improve exact reconstruction. These results apply to one fitting seed and the tested readout and interface budgets. A stronger probe or a different output format could change the diagnosis. A reliable gold-grid output control would make subsequent comparisons of state projections easier to interpret.

## Provenance and scope

The official public ARC-AGI-2 panel remains an exposed reproduction check. The ARC-Mini panel was screened for known family IDs, archived pairs, and RE-ARC verifier overlap. These screens leave broader semantic overlap unresolved. The matched-completion subset additionally conditions on the donor emitting a grid and is reported separately. The [confirmatory protocol](protocol.md#data-and-scoring) still requires a defensible independent family split with authoring or generator ancestry recorded before fitting.

The implemented interface reads donor state in one direction. A recipient-controlled input bridge, repeated invocation during reasoning, and language-native use remain later experiments.

## Reproduction

Run from the repository root in the pinned environment used for the [first pilot](pilot.md#reproduction). The prior `arc-graft-donor.json` supplies the native completion grids. The extraction cache stays local.

```sh
ARC_PYTHON=runs/emergence/theta-env/bin/python
$ARC_PYTHON -m atlas.glass.arc_representation oracle
$ARC_PYTHON -m atlas.glass.arc_representation extract
$ARC_PYTHON -m atlas.glass.arc_representation probe
$ARC_PYTHON -m atlas.glass.arc_representation probe-positions
$ARC_PYTHON -m atlas.glass.arc_representation aligned-cells
$ARC_PYTHON -m atlas.glass.arc_representation qwen --float32
```

The ledgers under `runs/glass/` are `arc-representation-oracle.json`, `arc-representation-readout.json`, `arc-representation-position-probes.json`, `arc-representation-aligned-cells.json`, and `arc-representation-qwen.json`. They include paired case IDs, predicted grids, and the per-case scores.
