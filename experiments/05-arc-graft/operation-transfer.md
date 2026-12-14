# Bounded graft budget, delegation, and operation codes

This sprint closes the current graft architecture and starts testing operations instead of answers. It asks three questions. Why did textual delegation fail after Qwen had qualified as a copier? Was the [dynamic graft](dynamic-boundaries.md) only undertrained? Does mdlARC hold a transformation that survives a change of query input?

## Textual delegation

In the dynamic panel, frozen Qwen received the open-loop native grid inside the few-shot puzzle prompt and solved one of six cases. The [copy oracle](native-decoding-audit.md) had qualified Qwen at 32/32, but with a bare copy prompt and no demonstrations. This replay keeps the six compact cases, the supplied shapes and the forced row separators, and varies only how the native grid is presented.

| Framing | Exact (gold) | Cells correct | Grids copied exactly | Cells matching the native grid |
| --- | ---: | ---: | ---: | ---: |
| "An ARC solver suggests: …" before the query (original) | 1/6 | 116/204 | 2/6 | 117/204 |
| The grid after the query, as that query's verified answer, with "Copy that output exactly" | 2/6 | 116/204 | 3/6 | 117/204 |
| The bare copy contract, with no demonstrations | 5/6 | 203/204 | 6/6 | 204/204 |
| Native continuation (reference) | 5/6 | 203/204 | — | — |

Without demonstrations Qwen copied all six native grids exactly and matched the solver. With the demonstrations in context it reproduced the native grid only two or three times, however the grid was framed. The demonstrations pull Qwen toward its own reading of the puzzle, away from the supplied answer. The failure is a conflict between the in-context task and the instruction. Copying itself is not the problem.

## Adapter learning curve

The four output adapters from the dynamic panel were refitted at 16, 64, 256 and 1,024 updates on the same eight fitting cases. Fitting success was measured first. Teacher-forced scores give Qwen and the donor the gold prefix and count argmax-correct colors. The wrong-puzzle teacher-forced control feeds each case another puzzle's donor states, cycled to length. Free generation follows the dynamic panel exactly.

| Updates | Fit, teacher-forced exact (recurrent · post-coda) | Fit, teacher-forced cells of 224 | Fit, free cells of 224 (open loop) | Held-out teacher-forced cells of 204, matched / wrong puzzle (post-coda) | Held-out free cells of 204, closed loop / wrong puzzle (post-coda) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen Qwen | 0 · 0 | 188 | 93 | 165 | 73 |
| 16 | 1 · 1 | 192 · 196 | 97 · 113 | 164 / 160 | 74 / 70 |
| 64 | 2 · 2 | 202 · 202 | 144 · 150 | 162 / 156 | 87 / 81 |
| 256 | 2 · 2 | 204 · 202 | 155 · 155 | 162 / 151 | 94 / 78 |
| 1,024 | 2 · 2 | 205 · 204 | 164 · 160 | 161 / 147 | 98 / 79 |

Neither dynamic adapter fitted its own training cases. At 1,024 updates both reached two of eight exact grids teacher-forced and in free generation. The static adapters reached one. The residual is recomputed every four colors and held in between, so one vector must serve four different colors. That schedule limits what any adapter of this form can fit, whatever its training budget.

Held-out teacher-forced accuracy never rose above frozen Qwen's 165 cells. Training did open a gap between matched and wrong-puzzle states, and it grew with the budget: at 1,024 updates the post-coda adapter scored 161 cells against 147 with another puzzle's states. In free generation the closed-loop post-coda graft reached 98 cells against 79 for its wrong-puzzle control and 73 for frozen Qwen. The largest share, 8 of the 19 cells, comes from one exposed case, at 50 cells against 42 for the shuffled control. Four other cases gained between one and five cells each, and no held-out grid was exact. The recurrent boundary showed a smaller and less consistent gap. This uses one seed and six held-out cases.

Under the rule fixed before the run, held-out results count only after the interface fits its training cases. This interface did not, so the held-out gap is not evidence that it transfers. The puzzle-specific gap that appears with training at the post-coda boundary is the first in this line of work. It would need a refresh at every color, which brings the design close to the direct logit interface, and several seeds. The architecture as built is deprioritized.

The fitting and held-out free rollouts at 256 and 1,024 updates ran in batches of two cases to stay within the laptop's memory. At 16 and 64 updates they ran as single batches. The wrong-puzzle pairings were kept fixed across the split. Batch composition can shift bfloat16 results by a few cells.

<!-- operation-codes -->

## Reproduction

Use the [pinned local setup](native-decoding-audit.md#reproduction). On a 16 GB laptop, cap the Metal memory pool as shown.

```sh
ARC_PYTHON=runs/emergence/theta-env/bin/python
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.35 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.3
$ARC_PYTHON -m atlas.glass.arc_delegation
$ARC_PYTHON -m atlas.glass.arc_graft_budget --budgets 16
$ARC_PYTHON -m atlas.glass.arc_graft_budget --budgets 64
$ARC_PYTHON -m atlas.glass.arc_graft_budget --budgets 256
$ARC_PYTHON -m atlas.glass.arc_graft_budget --budgets 1024
$ARC_PYTHON -m atlas.glass.arc_operation_code --steps 500 --batch 2
```

The commands write `arc-delegation.json`, `arc-graft-budget.json` and `arc-operation-code.json` under `runs/glass/`, with the fitted operation encoders alongside.
