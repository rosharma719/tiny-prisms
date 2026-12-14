# Gate 1: qualify a simulator on one teacher

The dynamics pilot (`dynamics-pilot.md`) asks a model to predict a held-out network's execution from a few observations. If that fails, it can fail because the context was not used, or because the simulator could never have represented the computation. This gate settles the second question first: with abundant data from a single teacher, can each candidate architecture learn to run that teacher?

Fixed before any candidate was trained.

## Teacher and data

- **Teacher.** `census/bfs/seed0` from the Cold Attention zoo: a census block with 146,424 block parameters, 8 loops and one pointer read-out (`pi`). It scores 100% on the official CLRS-30 BFS test split.
- **Exact torch port.** `atlas/census/simulator.py` reimplements the embedding, the census loop (with straight-through hard bits and the clipped witness mix) and the pointer read-out. Against the upstream JAX forward pass, the largest relative state error over 9 states is 3.5 × 10⁻⁷, and the pointer decisions match on all 36 check graphs (32 graphs of 16 nodes, 4 of 64). See `runs/census/simulator/verify.json`.
- **Graphs.** All graphs come from the CLRS BFS sampler (`atlas/census/simulator_data.py`). The teacher's trajectories are regenerated on the fly from the inputs.

| Split | Graphs | Nodes | Seed |
|---|---|---|---|
| Train | 16,000 | 16 | 650001 |
| Val | 512 | 16 | 650002 |
| Test | 1,024 | 16 | 650003 |
| Size (official CLRS-30 BFS test split) | 32 | 64 | — |

## Candidates

All four are matched to about 147k parameters.

| Candidate | Parameters | What it is |
|---|---|---|
| Step | 148,096 | The dynamics pilot's transition model: soft witness counts over k, row and column means, and an MLP. |
| Replica | 146,424 | The census block's own architecture, initialized as upstream does and trained from scratch. It shares the teacher's architecture, not its weights. |
| Triangle | 148,960 | A recurrent pair transformer. Pair (i, j) attends over k, with keys from (i, k) and (k, j) and values formed as the product of the two legs. Gated, with an MLP. |
| Memory | 147,302 | The continuous-memory CLRS recipient at width 70: pair state plus a GRU node memory. |

Every candidate maps a state z_t [128, N, N] to z_{t+1}, starting from the teacher's own embedding z_0.

**Training is identical for every candidate.**
- Loss: rollout error plus teacher-forced one-step error, each normalized by the teacher's per-loop variance, plus 0.1 × cross-entropy of the teacher's own pointer read-out on the predicted states.
- Optimizer: AdamW (weight decay 0.01), 5% warmup, cosine decay to 1%, gradient clipping at 1.
- Batch: 16 fresh training graphs per step.
- Learning rate: chosen per candidate from {3e-4, 1e-3, 3e-3} by val rollout error after 400 steps.
- Final runs: 3,000 steps, seeds 0 and 1.

**Controls.**
- Teacher: the replica holding the teacher's weights. It must be exact.
- Persistence: z_{t+1} = z_t.

## Scores

All scores are in the teacher's own coordinates. There is only one teacher, so there is no alignment.

- **State error.** Rollout and one-step 1 − R², per loop.
- **Read-out agreement.** The teacher's pointer read-out applied to the predicted states, compared with the teacher's decisions: per node after each loop, and per whole graph after loop 8. Accuracy against the gold BFS tree is also reported.
- **Interventions,** on the first 256 test graphs.
  - Why edit early: the teacher's 16-node decisions settle by loop 3 (graphs fully settled: 6% after loop 1, 34% after loop 2, 100% after loop 3). Editing later only tests copying.
  - The edit: after loop 1 or loop 2, one node's row is shifted cyclically, or two nodes' rows are swapped.
  - The task: the candidate, carrying any memory built on the true history, must predict the teacher's continuation from the edited state.
  - **Changed decisions** differ from the unedited run, so ignoring the edit gets none of them.
  - **Recomputed decisions** also differ from what the edited state itself reads out, so carrying the edit forward gets none of them either.
  - Persistence scores 0% on recomputed decisions. There are about 170 per 64 graphs across the four edit conditions.

## Pass bar

A candidate qualifies as a simulator of this teacher if both seeds meet all of the following on the 16-node test graphs:
- loop-8 node agreement ≥ 99%;
- whole-graph agreement ≥ 95%;
- recomputed-decision accuracy ≥ 90% in each of the four edit conditions.

The 64-node size split is reported but does not gate, since the candidates train only on 16-node graphs. A candidate that passes is the simulator for Gate 2, the conditional model whose encoder must give a reordered network the same code.

## Reproduction

```
PYTHONPATH=runs/census/tfstub:runs/census/src/cold-attention:. runs/census/jax-env/bin/python -m atlas.census.simulator_data
runs/emergence/theta-env/bin/python -m atlas.census.simulator verify
runs/emergence/theta-env/bin/python -m atlas.census.simulator run --candidates step --controls --threads 1 \
    --sweep-steps 400 --steps 3000 --seeds 0 1 --out runs/census/simulator/gate1-step.json
```

Repeat the last command with `--candidates replica`, `triangle` and `memory`, each with its own `--out` and without `--controls`.
