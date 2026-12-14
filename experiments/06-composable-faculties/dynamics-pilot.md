# Dynamics pilot: predicting another network's execution

**Status:** protocol fixed before any data was captured.

This is the first experiment of the computational dynamics track ([direction](direction.md)), and its objective is prediction. Can a model that has watched a network compute predict how that network will evolve on inputs it has not seen, for networks it was not trained on?

## Population and probes

- **Networks.** The 36 census networks of the 12 CLRS graph tasks (3 seeds each). They share one block configuration: a 128-channel pair state z, updated by one looped block. They also read the same input format.
- **Probes.** Fresh weighted graphs from the CLRS Bellman–Ford sampler at 16 nodes, all with a source. There are 16 support graphs and 16 query graphs, drawn from separate seeds that differ from the validation set used in the census.
- **Trajectories.** z after the input embedding (loop 0) and after loops 1 to 8, on every real node pair, for every network on every probe. Each network's own read-out head turns states into its task's decisions.

## The prediction task

A predictor receives:
- a network's support trajectories, which are its observations;
- the query graph's loop-0 state, which is the network's own encoding of the new input.

It must produce the network's states at loops 1 to 8 on that query. Two scores:
- **State error.** Mean squared error per loop, normalized by the variance of the network's own states at that loop (1 − R²), averaged over loops 1 to 8. One-step error (true z_t given) and rollout error (predictions fed back) are reported separately.
- **Decision agreement.** The share of the network's own read-out decisions (pointers or masks after loop 8) that the predicted states reproduce.

## Holdouts

- **Held-out seeds.** Train on two seeds of every algorithm and test on the third. This is done three ways, so every network is tested once.
- **Held-out algorithms.** Train on 9 algorithms and test on the other 3, over 4 folds that together cover all 12.

## Predictors and baselines

1. **Persistence.** z_{t+1} = z_t.
2. **CKA neighbor.** Run the most similar training network's own block, by CKA on the support graphs, on the query. States are mapped through activation alignment (`atlas/census/align.py`) so the neighbor's block can act on this network's coordinates.
3. **Per-network model.** A pair-state transition model of the same form as the learned predictor, trained from scratch on this network's support trajectories alone.
4. **Weight statistics.** The learned predictor, conditioned on the network's spectra and cross-layer invariants instead of its observations.
5. **Learned predictor.** A shared transition model g(z_t, c) → z_{t+1}, where c is a context computed from the support trajectories. It is trained across the training networks and applied unchanged to held-out ones.
6. **Oracle.** The network's own block. Its error is zero by construction, and it checks the scoring.

Each learned arm runs in native coordinates and in activation-aligned coordinates (residual channels matched to one reference network). This tests whether a good view improves prediction, not only latent geometry. Every learned arm reports its parameter count and training compute.

### Implementation choices, fixed before the full run

- **Context by adaptation.** The learned predictor is a shared pair-state transition model (`atlas/census/dynamics.py`). Each step computes soft witness counts over k of gated tests on (u, k) and (k, v), plus row and column means. The model is pretrained on every training network's support and query trajectories, with one-step and full-rollout losses normalized per network and loop. Its context for a held-out network comes from 300 adaptation steps on that network's support trajectories, the same budget the per-network scratch model gets.
- **CKA neighbor.** The training network most similar by linear CKA over support loops 1 to 8 supplies its own recorded trajectory on the same query graph. That trajectory is mapped into the held-out network's channels by composing both networks' alignment permutations, then rescaled per channel to match the support statistics.
- **Weight statistics.** This arm moves to a second pass, after the observation-only arms are measured.
- **Decision agreement on sparse outputs.** On mask tasks such as articulation points, persistence already agrees on 94.5% of decisions in the smoke run, because most entries are zero. Agreement is therefore compared only against the persistence and neighbor baselines on the same network, never read on its own.

## Decision rules

- **Prediction passes on held-out seeds** if the learned predictor beats persistence, the CKA neighbor and the per-network model on rollout state error and on decision agreement. It must win on at least 10 of the 12 algorithms, and by a paired sign test over networks at the 5% level.
- **Prediction generalizes** if the same holds on held-out algorithms. Passing on seeds but not algorithms is reported as recognizing trained computations, not modeling computation in general.
- **Good views help** if aligned coordinates lower held-out rollout error for the learned predictor by a paired test at the 5% level.
- **Weights add evidence** only if conditioning on observations plus weight statistics beats observations alone at matched compute.

## Follow-up: interventions

After the pilot comes targeted causal substitution on the same 36 networks, not an expansion to all 90. A pair-state slice of one network is replaced at loop 4 with the corresponding slice from another network, or with an edited value. The test is whether the predictor's response, and CKA similarity, predict the change in that network's later states and decisions. That separates representational similarity from causal similarity.
