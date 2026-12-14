# Recipient qualification: direct-training ceiling of the continuous-memory CLRS recipient

**Track:** P0 recipient qualification in `direction.md`.

**Question:** how well can the continuous-memory recipient reproduce a census teacher when trained on it directly, with no compiler involved? The run used more training steps and widths than the first pilot.

**Recipient:** `atlas/process/clrs_memory.py`. It keeps a pair state plus a GRU node memory.

**Teachers:** Cold Attention census networks `census/bfs/seed2` and `census/bellman_ford/seed2`. Their training panels hold 160 graphs of 16 nodes.

**Grid:** one seed (44), two modes, two widths, two step counts.

| Mode | What the recipient trains on |
|---|---|
| mixed | teacher-forced and free-running steps |
| free | free-running only |

| Width | Parameters |
|---|---|
| 32 | 46,944 |
| 64 | 128,192 |

Step counts were 1,000 and 4,000, both at batch 8. Raw results are in `runs/process/clrs-ceiling/`; each run took 9–35 CPU minutes.

**Scores**, all at loop 8:

| Score | Definition |
|---|---|
| Pointers | share of node pointers that match the teacher's |
| Exact | whole graphs where every pointer matches |
| Active edits | after an edit to the teacher's state at loop 4, the decisions the edit changes |
| Val | the 16-node validation panel, 32 graphs |
| Test | the official 64-node test panel, 32 graphs |

## Results

| Teacher | Mode | Width | Steps | Val pointers | Val exact | Val active edits | Test pointers | Test exact | Test active edits |
|---|---|---|---|---|---|---|---|---|---|
| BFS | free | 32 | 4000 | 99.2% | 30/32 | 34/34 | 37.4% | 0/32 | 32/32 |
| BFS | free | 64 | 1000 | 99.6% | 30/32 | 32/34 | 87.7% | 0/32 | 32/32 |
| BFS | free | 64 | 4000 | 99.0% | 29/32 | 34/34 | 62.5% | 0/32 | 32/32 |
| BFS | mixed | 32 | 4000 | 98.6% | 28/32 | 34/34 | 51.4% | 0/32 | 32/32 |
| BFS | mixed | 64 | 1000 | 98.2% | 25/32 | 32/34 | 80.2% | 0/32 | 32/32 |
| BFS | mixed | 64 | 4000 | 99.6% | 30/32 | 34/34 | 77.3% | 0/32 | 32/32 |
| Bellman–Ford | free | 32 | 4000 | 93.2% | 19/32 | 32/40 | 13.2% | 0/32 | 30/38 |
| Bellman–Ford | free | 64 | 1000 | 95.5% | 17/32 | 31/40 | 27.3% | 0/32 | 29/38 |
| Bellman–Ford | free | 64 | 4000 | 94.7% | 21/32 | 33/40 | 27.5% | 0/32 | 31/38 |
| Bellman–Ford | mixed | 32 | 4000 | 93.4% | 11/32 | 32/40 | 18.4% | 0/32 | 23/38 |
| Bellman–Ford | mixed | 64 | 1000 | 90.2% | 7/32 | 31/40 | 56.1% | 0/32 | 26/38 |
| Bellman–Ford | mixed | 64 | 4000 | 94.7% | 16/32 | 32/40 | 18.5% | 0/32 | 31/38 |

For comparison, the first pilot (`runs/process/clrs-memory-bfs.json`) used width 32, 240 steps, batch 2 and three seeds. BFS mixed mode matched 88% of pointers on val and 84–90% on test.

## Reading

- **At the training size, BFS is close to qualified.** The recipient reproduces up to 30 of 32 teacher executions exactly and follows the teacher's response to almost every active edit. Bellman–Ford is harder: at most 21 of 32 exact, and about 80% of active edits.
- **On graphs 4× larger, no configuration reproduces a single execution.**
  - Pointer agreement there falls as training lengthens: BFS mixed width 32 matched 84–90% of pointers after 240 steps and 51% after 4,000.
  - Width 64 holds up better at 1,000 steps (80–88% for BFS) than at 4,000 (62–77%).
  - With 160 training graphs of one size, longer training fits the 16-node trajectories at the expense of size generalization.
- **Active edits on 64-node graphs stay high for BFS (32/32).** There are only about 32 of them, and they concern few nodes, so this does not offset the collapse in whole-graph fidelity.
- **Verdict.** The recipient does not yet meet the "exact whole cases" bar outside the training size. Its in-distribution fidelity is high enough to qualify it on 16-node graphs.

## Next

1. **More training data.** The obvious confound is 160 training graphs. Gate 1 (`simulator-gate.md`) trains on 16,000 freshly sampled graphs and scores the 64-node official split. It includes this recipient at a parameter-matched width, so it answers whether size generalization is limited by data or by the architecture.
2. **Mixed sizes.** If data alone does not fix it, train on graph sizes 4–16 as the teacher was trained (its config samples sizes 4, 7, 11, 13 and 16).
3. **Select by test-like size.** Choose checkpoints by agreement on a held-out larger size, not on the 16-node val split, since the two diverge after about 1,000 steps.
