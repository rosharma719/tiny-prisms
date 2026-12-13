# Dynamic recurrent and post-coda grafts

This sprint tests when and where to read the frozen specialist. It pairs a shape-controlled Qwen integration experiment with a native recurrence-phase ablation. Prior work qualified exact copying given grid geometry, reconstructed the native output path, and verified that the donor cursor preserved native generation. [Native decoding audit](native-decoding-audit.md)

## Native recurrence by phase

The native replay uses the same ten compact cases as the previous graft pilot, with one identity view and a 160-token cap. Each arm generates its own grid, including its dimensions and end token. The depth named for prefill also produces the first next-token logits. Mixed-depth decoding switches the loaded recurrence configuration while keeping the physical weights unchanged. A downward switch keeps the first occurrence of each retained repeated block and the original downstream blocks' cache slots. An upward switch copies the last available cache for a physical block into any extra logical occurrences. Those copies get separate storage and are updated independently. The upward result therefore includes an explicit surrogate-cache intervention and gives an asymmetric comparison.

The early-deep switch waits for every still-active item in the batch to emit six colors before lowering depth. The arm can run deep for more than six tokens because rows have separators or finish early. Estimated FLOPs count dense matrix operations and attention dot products on the active, unpadded sequence lengths. They exclude embeddings, non-matrix operations, cache copies, and padded-device work. Wall time includes all of those costs and describes a single local run.

| Prefill / generation depth | Exposed exact | Screened exact | Estimated GFLOPs, ten cases | Relative to 6/6 | Wall seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 / 1 | 1/4 | 4/6 | 1,040 | 28.6% | 10.1 |
| 2 / 2 | 3/4 | 4/6 | 1,551 | 42.6% | 15.4 |
| 4 / 4 | 4/4 | 3/6 | 2,599 | 71.4% | 35.3 |
| 6 / 6 | 4/4 | 3/6 | 3,639 | 100.0% | 34.3 |
| 6 / 1 | 4/4 | 3/6 | 3,334 | 91.6% | 22.0 |
| 1 / 6 | 1/4 | 3/6 | 1,344 | 36.9% | 31.5 |
| 6 / 6, then 1 after the early colors | 4/4 | 3/6 | 3,381 | 92.9% | 21.9 |

The 4/4, 6/1, and early-deep arms each reproduced all ten grids from 6/6, including its wrong outputs. Constant depth 2 solved seven cases, trading away two of the 6/6 successes and gaining two others. Four of four exposed successes and three of six screened successes survived shallow decoding after deep prefill. The result suggests that the deep prefill and its cached representations did useful work on these puzzles. It does not separately identify transformation selection, and the low-to-high cache policy limits the reverse comparison.

## Dynamic graft design

The compact integration panel takes the two smallest-input exposed and four smallest-input screened cases from the original ten-case pilot. The adapter fits use the same eight official training cases as the earlier graft. The principal endpoint supplies test output dimensions and forces row separators. Each color is predicted freely from digits 0–9. This is a controlled, known-geometry task.

The recurrent interface reads the loop-6 exit at the current native position. The post-coda interface reads the final normalized native hidden state immediately before the output head. Both feed an identically sized MLP that adds a residual to the final Qwen hidden state before the frozen color rows of its output head. At a refresh the residual is recomputed, then held until the next refresh. Qwen's keys and values are unchanged by a refresh. Each adapter uses 16 updates on pretrained frozen Qwen hidden states and the corresponding teacher-forced native states. This trains four adapters, static and dynamic at each of the two boundaries. Open-loop and closed-loop inference share each fitted dynamic adapter. The direct logit reference adds the native color log probabilities with coefficient one and uses no learned projector.

The schedule refreshes before the first color and after each group of four colors. Both donors and recipients advance through every output slot, including fixed row separators. Open-loop donor state follows its own native colors under the same shape constraint. The closed-loop donor receives the colors Qwen selects. The shuffled arms feed Qwen's colors to a different puzzle from the same panel, and read that donor at the same positions. Static readouts keep their prompt-side donor state. The native continuation and textual delegation baselines receive the same color and row-separator budget as the grafts. Textual delegation supplies the open-loop native grid in the recipient prompt.

For the recovery assay, replace the first color with a deterministically wrong color and score the entire remaining suffix against the verifier. Shapes and row separators stay fixed. The closed-loop donor consumes the wrong color. The open-loop donor continues on its own prefix. No error-correction examples enter adapter fitting. The suffix target is separate from the immutable incorrect first color.

Each arm is charged for the same logical donor prefill and token updates, even when an open-loop trace is reused or the refreshed state is discarded. The ordinary recipient, tool, and native-only rows also receive the matched donor charge for comparison. The textual cue increases Qwen prefill cost. FLOP estimates report donor, recipient, and adapter operations separately. Measured wall time benefits from trace reuse, and we report it as operational timing.

## Dynamic graft results

Every arm writes the same 204 colors under the supplied shapes. The two exposed cases have 104 cells and the four screened cases have 100. Estimated GFLOPs are totals for the six cases. They include the matched donor charge of 1,677 GFLOPs that every arm except the native row pays on top of its own work. The four learned adapters add about 0.03 GFLOPs in all.

| Arm | Exposed exact | Screened exact | Cells correct | Estimated GFLOPs | Wall seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen Qwen | 0/2 | 0/4 | 73/204 | 4,205 | 15.7 |
| Native continuation | 2/2 | 3/4 | 203/204 | 1,677 | reused |
| Textual delegation | 0/2 | 1/4 | 116/204 | 4,480 | 20.4 |
| Recurrent, static | 0/2 | 0/4 | 73/204 | 4,205 | 20.0 |
| Post-coda, static | 0/2 | 0/4 | 71/204 | 4,205 | 15.9 |
| Recurrent, open loop | 0/2 | 0/4 | 79/204 | 4,205 | 18.0 |
| Post-coda, open loop | 0/2 | 0/4 | 72/204 | 4,205 | 16.5 |
| Recurrent, closed loop | 0/2 | 0/4 | 81/204 | 4,205 | 30.6 |
| Post-coda, closed loop | 0/2 | 0/4 | 74/204 | 4,205 | 38.1 |
| Recurrent, shuffled | 0/2 | 0/4 | 79/204 | 4,205 | 43.9 |
| Post-coda, shuffled | 0/2 | 0/4 | 70/204 | 4,205 | 31.7 |
| Direct logit, open loop | 0/2 | 0/4 | 114/204 | 4,205 | 17.2 |
| Direct logit, closed loop | 0/2 | 0/4 | 88/204 | 4,205 | 35.0 |

No learned graft and neither logit arm produced an exact grid. The native continuation solved five of the six cases with the same color budget, and textual delegation solved one.

The static readouts left Qwen's output essentially unchanged. The recurrent static arm reproduced the frozen grids exactly, and the post-coda static arm lost two cells. The dynamic recurrent arms gained six to eight cells over frozen Qwen. Eight of those cells come from one screened case, which rose from 8 to 16 correct cells in the open, closed, and shuffled arms alike. The matched closed-loop arm differs from its wrong-puzzle control by two cells on one exposed case. The gain therefore does not depend on the donor's puzzle-specific state. The post-coda dynamic arms stayed within three cells of frozen Qwen.

Adding the native color log probabilities moved Qwen furthest. Open-loop logits gained 41 cells over frozen Qwen and came within two cells of textual delegation. That arm reads a donor that follows its own colors, so much of its gain is the native answer showing through. Closing the loop cost 26 of those cells. When the donor consumes Qwen's colors, its next-token distribution follows Qwen's errors.

With 16 updates on eight fitting cases, neither learned interface transmitted the donor's answer to Qwen. This tests one adapter size, update budget, and refresh schedule. Larger budgets remain untested.

## Recovery from a wrong first color

The verifier scores the 198 colors that follow the replaced first color. The donor charges and estimated costs match the main panel.

| Arm | Suffix cells correct | Change from its unperturbed suffix | Wall seconds |
| --- | ---: | ---: | ---: |
| Frozen Qwen | 39/198 | −32 | 20.6 |
| Native continuation | 104/198 | −93 | 13.9 |
| Post-coda, open loop | 41/198 | −29 | 23.9 |
| Recurrent, closed loop | 16/198 | −62 | 41.7 |
| Post-coda, closed loop | 12/198 | −60 | 32.6 |
| Post-coda, shuffled | 49/198 | −19 | 35.4 |
| Direct logit, closed loop | 53/198 | −30 | 34.9 |

The change compares each arm with the same 198 positions in its main-panel grid. No arm recovered an exact suffix. One wrong color halved the native continuation's suffix accuracy, so the donor's own procedure does not correct an early error on these cases. Frozen Qwen also lost about half of its correct suffix cells.

The two closed-loop adapters fell well below frozen Qwen. Their losses concentrate on the first exposed case, where both scored zero suffix cells against 29 for frozen Qwen. The closed-loop donor consumes the wrong color, and its refreshed residual then pulls Qwen further from the answer. The wrong-puzzle post-coda arm scored above frozen Qwen, from one screened case that rose from 5 to 15 cells. The direct logit arm kept the most suffix cells among the recipient arms, with small gains over frozen Qwen spread across five cases. None of these interfaces turned the donor's continuing state into error correction.

## Predicted geometry

The predicted-shape rerun replaces the supplied dimensions with the shape of the archived six-loop native identity prediction, falling back to the test input's shape when no archived prediction exists. Across the full split, that predictor matched the verifier's shape on 10 of 12 exposed queries and 19 of 20 screened queries.

On the six compact cases, all six predicted shapes matched the supplied shapes. Every arm therefore received the identical forced output schedule, and the rerun reused the gold-shape grids for all thirteen arms. The shape predictor adds 1,681 GFLOPs to every arm, bringing each graft row to 5,887 GFLOPs and the native row to 3,358. The accuracy table above applies unchanged. This panel does not test how the grafts behave when the predicted shape is wrong. The three mismatched shapes fall outside it.

## Reproduction

Use the [pinned local setup](native-decoding-audit.md#reproduction). The estimated phase costs and per-case outputs are in `runs/glass/arc-recurrence-phase.json`. The compact graft writes `arc-dynamic-graft.json` and the independent geometry rerun writes `arc-dynamic-predicted.json` in the same directory.

```sh
ARC_PYTHON=runs/emergence/theta-env/bin/python
$ARC_PYTHON -m atlas.glass.arc_recurrence_phase
$ARC_PYTHON -m atlas.glass.arc_dynamic_graft --resume
$ARC_PYTHON -m atlas.glass.arc_dynamic_graft --predicted-shapes --resume
```

The official public panel is documented as exposed. All remaining queries are drawn from the earlier screened ARC-Mini panel, whose generator-level semantic overlap remains unresolved. A [sealed independent split](protocol.md#data-and-scoring) is still required for a confirmatory capability claim.
