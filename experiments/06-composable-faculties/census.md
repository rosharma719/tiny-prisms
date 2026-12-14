# 06A · Weight-space census

**Question.** Can a network's weights tell us which algorithm it computes, independent of seed? Released Theta-200M was the candidate. The population is the Cold Attention CLRS-30 zoo: 90 census networks (30 algorithms × 3 seeds, one shared block configuration), plus 59 networks of three other block types.

**Answer.** No, for released Theta's pooled latents. Theta is 71.1 points behind the spectra baseline, and 86.1 points short of the [pre-registered gate](protocol.md#first-run-fixed-before-any-theta-embedding-was-computed), which required beating spectra by 15. The failure has a specific cause. Theta's embedding changes when the hidden units of a network are reordered, even though the reordered network computes exactly the same thing. Seeds of one algorithm differ mostly in such orderings, so Theta finds no relation between them. Simple permutation-invariant statistics retrieve the algorithm 71% of the time.

**Scope.** The tests cover the released latent geometry under the tested pooling (mean over valid weight-token latents), on this one population of small looped networks. They do not show that Theta's token-level latents hold no functional information. Theta is also not built to recognize computational equivalence, and it may still preserve a computation under reconstruction: the [CLRS study](../process-reconstruction/clrs-discovery.md) found its reconstructions keep BFS and Bellman–Ford execution. Preserving a computation and representing it are different properties, and this census measures only the second.

A second test compares weight distances with functional distance, measured on shared probe graphs. Every weight representation, Theta included, mostly tracks how similar the algorithms' input interfaces are. Once that is removed, none reliably tracks the computation.

## Retrieval

Each network queries the other 89 census networks. A hit means the nearest neighbor computes the same algorithm. Representations are z-scored per dimension and compared by cosine. The core is the 13 tensors of the looped block. Input embeddings and read-outs are excluded, because they would reveal the task's interface.

| Core weights, 90 census networks | Top-1 | mAP | Seed-centered top-1 |
| --- | ---: | ---: | ---: |
| Released Theta | 0.0% | 0.047 | 0.0% |
| Random Theta | 0.0% | 0.055 | 0.0% |
| Raw weights | 0.0% | 0.028 | 1.1% |
| Per-tensor moments | 60.0% | 0.669 | 61.1% |
| Singular-value spectra | 71.1% | 0.781 | 71.1% |
| Chance | 2.2% | | |

Spectra beat Theta on 64 of 90 queries, and Theta beats spectra on none (exact McNemar p = 1e-19). The gate required Theta to beat spectra by 15 points. It is 71.1 points behind, 86.1 points short of the threshold.

For raw weights and for Theta, the nearest neighbor of every core embedding is a network with the same seed and a different algorithm: 90 of 90 for Theta and for raw weights. The zoo initializes each seed identically across algorithms, and both representations read that shared starting point. Subtracting each seed's mean (the secondary protocol) does not rescue either.

Other measures:

| Measure | Theta | Random Theta | Spectra | Moments | Raw |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full weights, within census, top-1 | 5.6% | 13.3% | | | |
| Shared core, compare_first → census (32 queries, chance 3.3%) | 15.6% | 0.0% | 9.4% | 0.0% | 3.1% |
| CLRS category AUC, per-algorithm means | 0.935 | 0.925 | 0.650 | 0.660 | 0.948 |
| Test score, leave-one-algorithm-out (Spearman) | 0.07 | −0.15 | 0.38 | 0.51 | −0.25 |

Across block types, Theta's 15.6% is not distinguishable from spectra's 9.4% (McNemar p = 0.63). The category AUC is high for raw weights and both Thetas alike, so it reflects the networks' coordinates, not anything Theta learned.

## Why: Theta reads unit order, not function

The census block's exact symmetries come from its code (`census_loop`, `mlp_update`). [`atlas/census/symmetry.py`](../../atlas/census/symmetry.py) verifies each one by running the authors' own forward pass on the reordered network and comparing every prediction, after every loop, with the reference predictions stored with the model:

| Symmetry | What moves together |
| --- | --- |
| MLP units (312) | f1 columns, bf1, f2 rows |
| Best-witness channels (64) | a and b columns, ba, bb, the channel's threshold th_t, o rows |
| Count pairs (32) | (more, same) channel pairs, kept intact |
| Residual channels (128) | every residual axis: embeddings, a, b, g, f1 inputs, g, o, f2 outputs, biases, read-outs |

On the validation split, all four symmetries and their composition give identical predictions after every loop for all 90 census networks. On the 64-node test split, this holds for the three networks checked there: BFS seed 0 and activity selector seeds 0 and 1. The negative control reorders a's test channels without moving o's rows. It changes predictions on 87 of the 90 networks. The exceptions are the three minimum networks, whose answers survive even the broken permutation; for them the check cannot distinguish a symmetry from a no-op.

Each census network then got three functionally identical copies, each under a fresh composition of all four symmetries. A representation of computation should place every copy nearest its own original.

| Representation | Copy's nearest original is its own | Mean rank of its own original (of 90) | Distance to own original ÷ to same-algorithm seeds |
| --- | ---: | ---: | ---: |
| Released Theta | 4.1% | 40.4 | 1.00 |
| Singular-value spectra | 100% | 0 | ~0 |
| Cross-layer invariants | 100% | 0 | ~0 |

To Theta, a reordered copy of a network is as far from its original as another seed of the same algorithm. Theta chunks each tensor into tokens in stored order and averages the latents. Whatever it learned about weights, it learned in one coordinate system per network, so two trained networks can be compared only if their units happen to align. This is the bottleneck the CLRS reconstruction review suspected in pooled weight encoders, measured directly.

### Canonical order does not rescue Theta

If unit order were Theta's only problem, giving every network one canonical order should fix it. `symmetry.canonical` sorts each verified group by a key the other groups leave unchanged: residual channels by the norm of their row across a, b, g and f1, then count pairs, witness channels and MLP units by the norms of their incoming weights. Any two symmetric copies become bit-identical, and the canonical network's predictions equal the original's after every loop (checked on BFS, insertion sort and LCS).

| Core weights, canonical order | Top-1 | mAP | Nearest neighbor shares the seed |
| --- | ---: | ---: | ---: |
| Released Theta | 1.1% | 0.072 | 41% (was 100%) |
| Random Theta | 0.0% | 0.047 | 32% |
| Raw weights | 5.6% | 0.101 | 38% |
| Singular-value spectra (unchanged) | 71.1% | 0.781 | 22% |

Canonical order removes the shared-initialization confound but does not align units that do the same job in different seeds. Norm order is a canonical form, not a correspondence. Theta's between-algorithm functional correlation falls from 0.41 to 0.12 under it. That signal is not specific to same-seed pairs: computed from same-seed pairs alone it is 0.21, and from cross-seed pairs alone 0.22, neither significant on its own. It is weak, and it depends on the stored coordinates. It is also fragile: z-scored over the 36 graph-task networks instead of all 90 census networks, the same correlation is 0.05.

### Activation alignment helps raw weights more than Theta

A true correspondence needs units matched by what they do. [`atlas/census/align.py`](../../atlas/census/align.py) matches every graph-task network to one reference (BFS seed 0), using activations on the shared probe graphs and Hungarian matching on correlation within each verified group:
- residual channels by pair states;
- count pairs and witness channels by test scores;
- MLP units by their hidden activations.

The matched reordering is a composition of verified symmetries, so each aligned network computes what its original does. Matched units correlate at 0.43 on average for residual channels (0.65 to 0.76 between seeds of BFS itself), 0.40 to 0.41 for test channels, and 0.20 for MLP units.

| 36 graph-task networks, core weights | Top-1 | mAP | Nearest neighbor shares the seed |
| --- | ---: | ---: | ---: |
| Raw weights, stored order | 0.0% | | 100% |
| Raw weights, activation-aligned | 58.3% | 0.680 | 22% |
| Released Theta, stored order | 0.0% | 0.072 | 100% |
| Released Theta, activation-aligned | 25.0% | 0.307 | 28% |
| Singular-value spectra | 86.1% | 0.913 | 14% |

Alignment is a real correspondence: raw weights go from useless to 58% retrieval. Theta improves, but it falls well below the aligned raw weights it encodes, so its encoding loses algorithm information that the coordinates carry. None of the four aligned or unaligned representations tracks loop-8 function once loop-0 similarity is partialled out (all partial correlations between −0.07 and 0.03, p > 0.4).

## Do weights track what networks compute?

Retrieval asks only whether algorithm labels can be recovered. A stricter test compares weight distances with functional distance. [`atlas/census/activations.py`](../../atlas/census/activations.py) runs the 36 census networks of the 12 graph tasks on one shared probe set: the 32 Bellman–Ford validation graphs, 16 nodes each, weighted, with a source. It records the pair states after the input embedding (loop 0) and after each of 8 loops. Functional similarity is linear CKA over real node pairs. CKA does not change under any permutation, or rotation, of the channels. It measures representational similarity on these inputs. It is not a measure of mechanistic or causal equivalence, and one probe set of Bellman–Ford graphs does not test how the networks respond to other inputs or to interventions.

| Loop | 0 (embedding) | 1 | 2 | 4 | 8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| CKA, same algorithm, other seed | 0.971 | 0.920 | 0.891 | 0.853 | 0.770 |
| CKA, other algorithm | 0.649 | 0.366 | 0.328 | 0.291 | 0.243 |

Seeds of one algorithm stay functionally close, and different algorithms drift apart with each loop. The same matrix gives an activation arm for retrieval, restricted to these 36 networks (chance 5.7%):

| Graph-task networks (36) | Top-1 |
| --- | ---: |
| Activations, CKA after the embedding only (loop 0) | 63.9% |
| Activations, CKA after loop 1 / 4 / 8 | 77.8% / 83.3% / 91.7% |
| Singular-value spectra, core weights | 86.1% |
| Cross-layer invariants, core weights | 80.6% |
| Released Theta, core weights | 0.0% |

The looped computation separates the algorithms more than the input embedding does, and after eight loops it beats every weight representation. The weight representations were then compared with this ground truth. The cross-layer invariants ([`atlas/census/invariants.py`](../../atlas/census/invariants.py)) are a hand-built structure-preserving baseline:
- singular values, traces and pairwise traces of the six residual-to-residual paths through the block (gate, the count and witness paths via a and b, and the MLP's linear path);
- set statistics over witness channels, count pairs and MLP units.

They are exactly invariant under every verified symmetry; the largest change is 1e-14. A broken permutation moves them by 45.

| Representation | All 630 pairs vs loop 8 (Mantel p) | Between algorithms, 66 task pairs vs loop 8 (p) | Between algorithms vs loop 0 (p) | Loop 8 with loop 0 partialled out (p) |
| --- | ---: | ---: | ---: | ---: |
| Released Theta | 0.02 (0.30) | 0.41 (0.005) | 0.42 (0.003) | 0.24 (0.07) |
| Random Theta | −0.07 (0.97) | −0.07 (0.64) | 0.16 (0.17) | −0.18 (0.82) |
| Cross-layer invariants | 0.39 (0.0001) | 0.29 (0.02) | 0.36 (0.009) | 0.13 (0.15) |
| Per-tensor moments | 0.29 (0.0002) | 0.14 (0.13) | 0.45 (0.002) | −0.11 (0.81) |
| Singular-value spectra | 0.28 (0.0001) | 0.14 (0.13) | 0.24 (0.04) | 0.02 (0.42) |

Three points:

- **Network level.** The invariants track functional distance best (0.39), and Theta not at all (0.02). The unit-order effect above swamps Theta's network-level distances.
- **Algorithm level.** Averaging over seeds cancels the ordering noise. Theta's task-averaged distances then track between-algorithm functional similarity best of all (0.41), where random Theta shows nothing. This signal is fragile: it falls to 0.12 under a canonical unit order and to 0.05 when z-scored over the 36 graph networks alone (see above).
- **The interface confound.** Every representation tracks loop-0 similarity at least as well as loop-8 similarity. Loop 0 is the input embedding alone, before any computation. With it partialled out, nothing reaches p < 0.05. What weights reveal about algorithm similarity here is mostly which algorithms read similar inputs, not how they process them.

## What this changes

- **06A gate: failed.** Pooled Theta-200M latents are not used as the representation of computation. Theta stays as a native weight-reconstruction baseline. Activations are the stronger signal here: after eight loops, CKA retrieves the algorithm for 91.7% of graph-task networks, above every weight representation on the same networks. Whether activation similarity predicts responses to new inputs and interventions is untested. The behavior arm remains open.
- **Structure-preserving weight processing is necessary but not sufficient.** Exact invariance fixed retrieval and network-level functional tracking; a canonical unit order did not, because it does not establish correspondence across runs. Activation alignment does establish one, and raw weights then retrieve 58% of graph networks, but Theta on aligned weights reaches only 25%. Hand-built invariants still did not capture the computation beyond the interface. A learned encoder must respect the verified symmetries, for example a graph metanetwork over the block's units or an encoder trained on permuted views, and it must be judged by the partialled functional test, not by retrieval.
- **Teacher population.** The 90 census networks now have a verified symmetry group, a reproducible forward pass, and a functional similarity matrix for the 36 graph-task networks. This expands the six training checkpoints of the [CLRS reconstruction](../process-reconstruction/clrs-discovery.md) by fifteen times under one block configuration.

## Reproduce

The upstream package (github.com/NeoVand/cold-attention at ba996bb) runs in a light JAX environment. `dm-clrs` 2.0.3 is installed without TensorFlow, which it needs only for type checks and its dataset builder; `runs/census/tfstub` supplies stand-ins.

```sh
uv venv -p python3.12 runs/census/jax-env
VIRTUAL_ENV=runs/census/jax-env uv pip install "jax==0.8.0" "jaxlib==0.8.0" optax numpy safetensors absl-py attrs \
  chex dm-haiku ml_collections toolz six opt-einsum tqdm
VIRTUAL_ENV=runs/census/jax-env uv pip install --no-deps dm-clrs==2.0.3
git clone https://github.com/NeoVand/cold-attention runs/census/src/cold-attention   # ba996bb
# official splits, then the checks (CPU)
(cd runs/census/src/cold-attention && for t in $(ls ../../cold-attention/census); do for s in test val; do
  PYTHONPATH=../../tfstub:. ../../jax-env/bin/python -m witness_clrs.generate ../../clrs-data $t $s; done; done)
PYTHONPATH=runs/census/src/cold-attention:. runs/census/jax-env/bin/python -m atlas.census.symmetry val
PYTHONPATH=runs/census/src/cold-attention:. runs/census/jax-env/bin/python -m atlas.census.activations
# Theta (8B LAPE producer, then embeddings), the census analysis, the views and the functional comparison
runs/emergence/theta-env/bin/python -m atlas.census.lape
runs/emergence/theta-env/bin/python -m atlas.census.embed
runs/emergence/theta-env/bin/python -m atlas.census.analyze
runs/emergence/theta-env/bin/python -m atlas.census.theta_views
runs/emergence/theta-env/bin/python -m atlas.census.functional
runs/emergence/theta-env/bin/python -m atlas.census.canonical_theta
PYTHONPATH=runs/census/src/cold-attention:. runs/census/jax-env/bin/python -m atlas.census.align record
runs/emergence/theta-env/bin/python -m atlas.census.align embed
```

The first LAPE run left out Theta's layer prompt and failed its own reproduction check against Theta's stored vectors (mean cosine 0.74). With the prompt, it passed at 0.9997 mean and 0.9988 minimum over 40 stored strings, and only then embedded the 59 Cold Attention layer strings.
