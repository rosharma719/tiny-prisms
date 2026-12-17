# 11 · Blind operator discovery (2026-12-17)

Follow-up to ../10-spectral-operators. Can the effects of interventions identify a compact computational state without privileged nuisance reset or semantic coordinates?

## Reproduction

Run from repository root (Node, no dependencies):
```sh
node experiments/11-blind-operator-discovery/pilot.mjs > /tmp/blind-results.json
node experiments/11-blind-operator-discovery/alignment.mjs > /tmp/alignment-results.json
```
The two scripts were executed in a JavaScript runtime; the full outputs are committed alongside them. The first oversized naive comparison sweep timed out; the final noisy experiment uses packed binary fingerprints and at most 36 sampled length-three words.

## Method

For an initial state s and a collection W of action words, encode the equivalence relations w(s)=v(s), comparing only words of the same length by default. Canonically number the endpoint equivalence classes in word order. This fingerprint is invariant to arbitrary state permutations. No bit labels, nuisance labels or predefined computational feature vocabulary enter fingerprint construction. It is a finite-state behavioral invariant, not a learned neural encoder or a spectral method. A resettable action interface and repeatable trajectories are assumed.

Simulators have 64 observable states (8 computational values x 8 nuisance values), shuffled independently. Nuisance is persistent, advances modulo 8 every step, or advances by an action-dependent amount. Six primitives comprise flips, rotation, swap, and nonlinear Toffoli. Train the quotient transition table on four nuisance groups, evaluate on the other four. Semantic decoding is a majority label readout fit on source states for evaluation only; dynamics are learned without labels. Groups are known only for splitting. Score 64 seeded eight-step compositions, without re-encoding between steps. All primitive actions are available during fitting; novel compositions are not novel primitive actions.

| Available primitives (persistent or common clock, same-depth words) | depth | classes | semantic exact at 8 steps | abstract exact |
|---|---:|---:|---:|---:|
| flips | 2 | 1 | 12.5% | 100% |
| affine subset | 2 | 4 | 50% | 100% |
| full | 1 | 6 | 46.1% | 67.0% |
| full | 2 | 8 | 100% | 100% |
| full, action-dependent clock | 2 | 8 | 100% | 100% |

The negative controls are essential: a single-class quotient can achieve perfect abstract rollout and still be useless for semantic extraction. The flip action system has a transitive symmetry; endpoint equality words cannot distinguish absolute bit values. The affine subset has complementary-state ambiguity. The full action set distinguishes all eight values in this system, but that is not a universal guarantee. Nuisance dynamics tested here are specially structured; arbitrary stochastic or coupled nuisance has not been solved.

## Continuous observations

Independent 12-dimensional random Gaussian embeddings for each full state and each lineage; isotropic Gaussian observation noise with per-coordinate standard deviation sigma. Threshold calibrated from 512 repeated same-state measurements (99th percentile), then equality bits compared via Hamming nearest neighbor, averaging ties. Shared action IDs in this arm. Repetition arm simulates the mean of independent noisy measurements by reducing noise by sqrt(reps); it does not spend actual repeated forward passes. Four seeds, 64 queries each. Chance 12.5%.

| sigma | 6 words (depth 1) | 42 words (depth 2) | 78 words (depth 3) | 78 words, 4-measurement equivalent |
|---:|---:|---:|---:|---:|
| .05 | 72.6% | 100% | 100% | 100% |
| .25 | 72.6% | 100% | 100% | 100% |
| .5 | 63.3% | 96.9% | 100% | 100% |
| 1 | 15.8% | 38.5% | 49.2% | 100% |

At sigma 1, different-state specificity falls to about .38, so endpoint equality recognition, rather than exact-signature identifiability, is a major bottleneck. Noisy alignment is a retrieval test, not demonstrated noisy autonomous execution. Random embeddings are not neural checkpoints.

## Remove shared action identifiers

Independently shuffle six action columns and state labels in source and target. Search all 720 permutations, maximize overlap of the unlabeled fingerprint histograms. No paired states or semantic labels are used in fitting. Source/target share the same primitive set in the positive case, with two negative variants (duplicate flip replacing Toffoli, or a different Toffoli orientation). Four seeds.

At depth two, each of the three nuisance modes uniquely identifies the true action permutation, with 100% state alignment. For persistent/common-clock controls, a duplicate flip gives 0% histogram overlap and alternate Toffoli gives 12.5%; in action-dependent clock both give 0%. At depth one the true mapping is ambiguous (2 or 720 maximizers). This is a small factorial search, not a scalable action discovery algorithm, and assumes both systems have six accessible actions. Mismatch rejection is only tested on these two variants.

## Probe subset selection

Greedily choose words maximizing empirical fingerprint entropy on source states, with random selection as control. Apply the selected words unchanged to an independent target state labeling, eight seeds. This is OFFLINE subset selection using access to the entire candidate pool of 42 words at training time, not an online active-learning acquisition-cost result. Numbers count retained target queries only; multi-step words cost multiple transitions.

| target word count | random, common clock | greedy, common clock | random, action clock | greedy, action clock |
|---:|---:|---:|---:|---:|
| 4 | 28.1% | 81.3% | 15.6% | 34.4% |
| 6 | 39.1% | 98.4% | 17.2% | 57.8% |
| 8 | 60.9% | 100% | 17.2% | 70.3% |
| 12 | 84.4% | 100% | 31.3% | 90.6% |
| 16 | 95.3% | 100% | 43.8% | 96.9% |

Entropy selection can overfit nuisance if nuisance generates distinguishing equality patterns; not ruled out here. Next: train a noisy metric on independently repeated interventions, compare against distance and CCA baselines, test arbitrary stochastic nuisance, and test learned graph processor trajectories on held-out lineages and intervention families. Use action-word fingerprints as a cross-architecture pairing signal for the spectral/closure objective; test an amortized encoder that requires fewer teacher calls than explicit probing. Account for all source/target queries, storage and compute. Neither neural capability transfer nor a win over INT4 is established.
