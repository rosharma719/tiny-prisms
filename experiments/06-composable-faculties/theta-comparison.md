# Theta head-to-head on the census graph networks

**Question.** On one population and one task, how do released Theta, Theta with the permutation problem fixed, and a JEPA-style encoder trained on execution compare with the census baselines?

**Answer.**
- Fixing unit order does not rescue Theta:
  - in canonical order it still retrieves 0% of the 36 graph-task networks;
  - with units matched across networks by their activations it reaches 25%, below the 58% of the same aligned raw weights.
- A small JEPA-style encoder, trained without labels and scored only on networks it never saw, reaches 69% (seed held out) and 77% (algorithm held out). That is far above Theta.
- It is below weight spectra and activation CKA (86% each), though not significantly so in most runs.
- It is not reliably above the same encoder untrained (63%). A random encoder over normalized activations already does most of the work.

## Setup

- **Population.** The 36 graph-task networks of the Cold Attention census: 12 algorithms × 3 seeds.
- **Task.** Algorithm retrieval: each representation is z-scored over the 36 and compared by cosine nearest neighbor, over all 36 queries (`analyze.standardize`, `analyze.retrieval`). Chance is 2/35 = 5.7%.
- This is the population of the census activation result (91.7%). The often-quoted 71.1% for spectra is on all 90 census networks; on these 36, spectra get 86.1%.

| Arm | Source |
| --- | --- |
| Theta, stored order | Released Theta-200M on core weights (`theta-embeddings.npz`) |
| Theta, canonical order | Units sorted by `symmetry.canonical` before encoding (`canonical-embeddings.npz`) |
| Theta, activation-aligned | Units matched to `census/bfs/seed0` by activations (`align-report.json`; aggregate only) |
| Spectra, raw weights | Same files |
| Activations | Linear CKA on the 16 support probe graphs after loop t |
| JEPA encoder | Trained on execution, below; three seeds |
| Untrained encoder | The same architecture at random initialization; same three seeds |

**JEPA encoder** (`atlas/census/theta_compare.py`).
- **Input:** pair states z [graph, loop, channel, N, N] from `runs/census/trajectories`, the support split (16 Bellman–Ford graphs, 16 nodes).
- **Architecture:** one token per (channel, graph). Attention runs across graphs for each channel. An order-free pool over channels makes one token per graph, so channel order cannot matter. Attention then runs across graphs, followed by a pool into a 64-number code.
- **Objective:** the context code for loops 0–4 on 8 graphs is used to predict, in latent space, the target encoder's code for loops 4–8 on 8 other graphs, with the channels permuted.
  - The target encoder is an exponential moving average of the context encoder.
  - A variance–covariance term prevents collapse.
  - Training is 600 steps with batch 8 and no labels.
- **Retrieval code:** the context code over all 16 graphs, joined with the target code.
- **Held-out scoring:**
  - Seed split: three folds, each training on two seeds (24 networks) and querying the third seed's 12.
  - Algorithm split: four folds of three algorithms, each training on 27 networks and querying the held-out 9. The correct matches for those queries are also unseen.
  - The gallery is always the other 35 networks, encoded by that fold's encoder.

## Results

| Representation (36 networks) | Top-1 |
| --- | ---: |
| Released Theta, stored order | 0.0% |
| Released Theta, canonical order | 0.0% |
| Released Theta, activation-aligned | 25.0% |
| Random-init Theta, stored / canonical | 0.0% / 2.8% |
| Raw weights, canonical / activation-aligned | 2.8% / 58.3% |
| Singular-value spectra | 86.1% |
| Activations, CKA after loop 0 / 1 / 4 / 8 | 63.9% / 83.3% / 86.1% / 86.1% |
| JEPA encoder, seed held out | 68.5% ± 5.8 (75.0, 63.9, 66.7) |
| JEPA encoder, algorithm held out | 76.9% ± 1.6 (77.8, 77.8, 75.0) |
| Untrained encoder | 63.0% ± 10.5 (75.0, 58.3, 55.6) |

Spread is the standard deviation over three training seeds. The untrained encoder does not depend on the fold, so it scores the same under both splits.

**Paired query-level tests** (exact McNemar; wins/losses over 36 queries):

| JEPA run | vs spectra | vs CKA loop 8 | vs untrained, same seed |
| --- | --- | --- | --- |
| Seed split, seed 0 / 1 / 2 | +1/−5 (p 0.22), +1/−9 (p 0.02), +1/−8 (p 0.04) | +2/−6, +3/−11, +4/−11 (p 0.29, 0.06, 0.12) | +5/−5, +8/−6, +7/−3 (p 1.0, 0.79, 0.34) |
| Algorithm split, seed 0 / 1 / 2 | +2/−5, +2/−5, +1/−5 (p 0.45, 0.45, 0.22) | +4/−7, +4/−7, +4/−8 (p 0.55, 0.55, 0.39) | +5/−4, +10/−3, +10/−3 (p 1.0, 0.09, 0.09) |

## Reading

- **Theta's failure is not only unit order.** A canonical order removes the order effect without creating correspondence between networks. Activation alignment does create correspondence, yet Theta then keeps less than half of what the aligned raw weights carry.
- **The trained encoder beats Theta by a wide margin but does not beat the training-free baselines.** Spectra and CKA are ahead in every run, significantly so (p < 0.05) for spectra in two of the six runs.
- **Training adds little that is detectable here.**
  - On the algorithm split, two of three seeds gain 10 queries and lose 3 against the untrained encoder (p = 0.09 each).
  - On the seed split, the gains are smaller and not significant.
  - The architecture's built-in invariances, applied to normalized activations, account for most of its score. This matches CKA's 64–86% without any training.
- **Scale.** Each fold trains on 24–27 networks for 600 steps. This tests whether a small encoder learns anything transferable from very few networks, not what a JEPA could do with a large population.
- **Retrieval is not the target.** The direction (`direction.md`) treats retrieval as a sanity check. The question that matters is whether the representation helps predict or acquire withheld computation; the dynamics pilot tests that.

## Reproduction

```
CENSUS_RUNS=runs/census runs/emergence/theta-env/bin/python -m atlas.census.theta_compare --threads 1
```

Results: `experiments/06-composable-faculties/results/theta-comparison.json` (per-query hits for every arm except the aligned ones), with the training log beside it. Run at the lowest CPU priority on one thread alongside Gate 1; the wall time was about 5.5 hours.
