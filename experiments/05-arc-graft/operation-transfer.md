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

## Operation codes

Does mdlARC hold a transformation that can be carried to a query the donor never saw? The donor is frozen mdlARC. It reads a task's demonstrations with one pair held out, so it never sees the query. An encoder of 8 learned queries attends over the donor's states at one exit and produces 8 vectors. The recipient is the same frozen mdlARC, given only a one-cell stub demonstration whose input-cell embeddings are overwritten by the code, followed by the held-out query. Only the encoder trains: 500 updates of 2 tasks each, with teacher-forced loss on the query's output.

Exit 0 is the prelude output: the demonstrations in context, before any recurrence. It tests whether a code carries more than compressed demonstrations. Exits 1 to 6 follow the recurrent loop.

The tasks are ARC-AGI-2 training tasks of at most 100 cells per grid, split by task: 885 training items and 192 held-out items from 64 tasks. The screened set adds 45 items from 15 ARC-TGI families. The fit probe uses 192 training items. Controls are the native recipient with the full demonstrations, the stub with no code, and a code from another task.

| Held-out (192 items, 64 tasks) | Exact | Loss per token |
| --- | ---: | ---: |
| Native: full demonstrations | 180 | 0.003 |
| Stub, no code | 0 | 0.875 |
| Exit 0 (prelude), matched / wrong task | 2 / 0 | 0.269 / 0.355 |
| Exit 1, matched / wrong task | 3 / 0 | 0.222 / 0.455 |
| Exit 2, matched / wrong task | 4 / 1 | 0.225 / 0.436 |
| Exit 4, matched / wrong task | 4 / 0 | 0.222 / 0.404 |
| Exit 6, matched / wrong task | 3 / 0 | 0.239 / 0.437 |

| Fit probe (192 training items) and screened ARC-TGI (45 items) | Fit exact, matched | Fit loss, matched / wrong | Screened exact, matched | Screened loss, matched / wrong |
| --- | ---: | ---: | ---: | ---: |
| Native | 179 | 0.005 | 27 | 0.185 |
| Stub | 1 | 0.932 | 0 | 0.772 |
| Exit 0 | 1 | 0.292 / 0.381 | 0 | 0.356 / 0.426 |
| Exit 1 | 7 | 0.204 / 0.489 | 0 | 0.305 / 0.488 |
| Exit 2 | 6 | 0.201 / 0.483 | 0 | 0.318 / 0.496 |
| Exit 4 | 5 | 0.204 / 0.448 | 0 | 0.322 / 0.464 |
| Exit 6 | 4 | 0.224 / 0.459 | 0 | 0.356 / 0.501 |

The codes fail both rules fixed before the run. They do not fit their own training tasks: at most 7 of 192 fit items are exact, against 179 for the native recipient. On held-out tasks, a matched code beats the wrong-task code by at most 4 items, far short of the required 20 points.

The loss shows what the codes do carry. Any code, even a wrong-task one, cuts the stub's loss by about half. Most of that is the shape of an ARC answer, not the task. The task-specific part is the gap between the matched and wrong-task codes. It is 0.09 per token from the prelude and 0.18 to 0.23 from the recurrent exits. Recurrence roughly doubles the operation information the encoder can extract over compressed demonstrations. Exit 1 carries the most (0.23), and later exits slightly less. None of it is enough to fix a single answer reliably. Exact transfer of operations through 8 vectors at the input does not work in this form.

Every score here is teacher-forced: the recipient sees the gold output prefix and must predict each next token. Free generation was not run. Even under this favorable evaluation, the best code makes 4 of 192 held-out outputs exact.

The result does not show which requirement fails. Four things must work at once:
- mdlARC must form a reusable representation of the task;
- 8 learned queries must extract it;
- 8 vectors must have the capacity to hold it;
- the recipient must be able to read those vectors as input embeddings.

The encoder did not fit its own training tasks, so the interface itself is not qualified. The next step is an oracle: optimize 8 vectors directly for each task, with no encoder, and test them on that task's unseen queries. If even optimized codes fail, extraction is not the only bottleneck. Capacity and injection point (input embeddings, a deeper layer, or persistent cross-attention memory) are the variables after that.

This is one seed, one encoder size (8 vectors) and one injection point. The native gap is large: 180 of 192 exact with the demonstrations, against 4 with the best code.

### Oracle codes

The oracle removes the encoder: is the interface itself usable? For each item, a code is optimized directly on that item's own demonstration pairs, and then tested on the query it never saw (`atlas/glass/arc_code_oracle.py`).

**Setup.**
- **Items:** the first held-out item of each of the first 32 held-out tasks, with 119 demonstration pairs in all.
- **Recipient:** frozen mdlARC. The code replaces the activations at the stub demonstration's input cells.
- **Injection points:** three.
  - Token embedding.
  - Prelude output, once before the loop.
  - Loop output at every iteration, so the code is re-asserted each loop.
- **Capacities:** 8, 32 and 128 vectors.
- **Optimization:** codes start from the stub's own activations, then take up to 150 Adam steps, stopping early once every demonstration is exact.
- **Wrong-task control:** another item's code, applied to this item's query.
- **Native reference:** the same 32 queries with the full demonstrations in context.

**Results.** Out of 32 queries; the native model, with the full demonstrations in context, solves 31 (NLL 0.0011 per token).

| Injection | Vectors | Demonstrations fitted | Held-out exact (teacher-forced) | Held-out exact (greedy) | Held-out NLL / token | Wrong-task exact | Wrong-task NLL / token |
|---|---|---|---|---|---|---|---|
| Embedding | 8 | 119/119 | 8 | 8 | 0.113 | 0 | 0.652 |
| Embedding | 32 | 119/119 | **14** | **14** | 0.092 | 0 | 0.680 |
| Embedding | 128 | 118/119 | 13 | 13 | 0.069 | 0 | 0.793 |
| Prelude | 8 | 118/119 | 7 | 7 | 0.108 | 0 | 0.436 |
| Prelude | 32 | 119/119 | 6 | 6 | 0.090 | 0 | 0.494 |
| Prelude | 128 | 119/119 | 5 | 5 | 0.078 | 0 | 0.497 |
| Every loop | 8 | 119/119 | 6 | 6 | 0.104 | 0 | 0.586 |
| Every loop | 32 | 119/119 | 9 | 9 | 0.081 | 0 | 0.671 |
| Every loop | 128 | 119/119 | 7 | 7 | 0.101 | 0 | 0.920 |

**Reading.**
- **The interface is usable but lossy.** Every configuration fits its own demonstrations. The best code (32 vectors at the embedding) carries enough of the task to solve 14 of 32 unseen queries, against 0 for a wrong-task code and 4 of 192 for the trained encoder.
- **Codes mostly memorize their demonstrations rather than capture the rule.** A code that fits all of an item's demonstrations still fails on its query in more than half the items. Held-out loss falls with more vectors, while exact accuracy peaks at 32. Fitting stops as soon as the demonstrations are exact, so nothing pushes a code toward the general rule.
- **Injecting deeper does not help.** The embedding beats both the prelude and the per-loop injection. A code re-asserted at every loop does not behave like a better persistent memory here.
- **Greedy decoding matches teacher-forced exactness in every configuration.** No answer is lost to free generation.

**Implication for extraction.** An encoder cannot beat this oracle, so the ceiling for operation codes through this interface is about 14 of 32 queries. That is half the native rate, and it is achieved with per-item optimization. Before training another extractor, the interface needs a training signal that rewards generalization. Two options:
- **Leave-one-out fitting:** fit on all but one demonstration and select on the held-out one.
- **Cross-attention memory:** rather than overwriting the stub's cells.

These figures come from one item per task, 32 tasks and one seed.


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
$ARC_PYTHON -m atlas.glass.arc_operation_code --steps 500 --batch 2 --exits 0 1 2 4 6
PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4 \
  $ARC_PYTHON -m atlas.glass.arc_code_oracle --tasks 32 --steps 150 --points embed prelude loop --shapes 1x8 4x8 8x16
```

The commands write `arc-delegation.json`, `arc-graft-budget.json`, `arc-operation-code.json` and `arc-code-oracle-32.json` under `runs/glass/`, with the fitted operation encoders alongside.
