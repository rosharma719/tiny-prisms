# 12 · Costed discovery: positive controls and next neural gates

## Motivation

Predictive state representations (Littman, Sutton, Singh, NIPS 2001 / proceedings 2002), Myhill–Nerode equivalence, Angluin L* (membership plus equivalence queries), bisimulation (Ferns et al. 2004; Zhang et al. 2021), and controlled Koopman/EDMD are direct prior art. Our differentiator should be amortized discovery cost across trained neural systems under distinct access models, not state abstraction itself.

- https://proceedings.neurips.cc/paper/2001/hash/1e4d36177d71bbb3558e43af9577d70e-Abstract.html
- https://www.sciencedirect.com/science/article/pii/0890540187900526
- https://arxiv.org/abs/2006.10742
- https://arxiv.org/abs/1408.4408
- https://proceedings.mlr.press/r11/boots13a.html
- https://arxiv.org/abs/2302.14040
- https://arxiv.org/abs/2312.04501

## Toy access separation

Run `node experiments/12-costed-discovery/pilot.mjs`. A hidden binary word of length H has a terminal success output only on the exact word; any wrong action enters absorbing failure. Reset available. Hidden one-hot progress states are randomly permuted; a probe can tell if its endpoint equals reset state. Test one possible next bit using a replay of the discovered prefix, infer the other on failure, and verify the full word. No state-coordinate semantics required. 256 seeded correctness checks per H; the sampled PRNG keys are not a uniform statistical sample, so black-box costs are exact analytical uniform-prior results. The activation solver's cost is independent of key. Count H(H+1)/2+H transitions including verification, H+1 episodes, (H+1)^2 activation scalars including initial read. Do not equate a scalar read with a network FLOP in real deployment.

| H | Exact mean terminal-only steps | Activation steps | Activation scalars | Terminal success with 2048 steps | Activation success |
|---:|---:|---:|---:|---:|---:|
| 8 | 1028 | 44 | 81 | 100% | 100% |
| 12 | 24582 | 90 | 169 | 4.1504% | 100% |
| 16 | 524296 | 152 | 289 | 0.1953% | 100% |
| 20 | 10485770 | 230 | 441 | 0.00973% | 100% |

For a uniformly random hidden word with no side information, every failed full-word membership query rules out exactly one candidate. Distinct-query discovery probability is min(1, floor(B/H)/2^H) for B transitions; no credit for an unverified guess. An equivalence oracle or prefix feedback changes this result. This is not a bound on arbitrary black-box model extraction.

Separate threshold-circuit control: the output is 1 only if all H input bits match a hidden word. With a clipped binary output this is a point-function search; with the additive signed match margin exposed as a black-box score, one baseline plus H single-bit edits plus verification recovers the key in H+2 evaluations. An explicit key in weights costs H words to read, an oracle representation not a general neural weight extractor. No trained neural networks, real backdoors, or wall-time claims.

## Preregister proposed real-network comparisons (not run)

Access arms: outputs only (hard and logits separately), outputs+passive activations, outputs+active internal state interventions, weights only with symmetry-respecting encoder, weights+outputs and full hybrid. Compare active automata/PSR/Hankel SVD, bisimulation and EDMD, random and learned intervention policies. For NFN/GMN compare invariant pooled retrieval and equivariant operator/trajectory decoder, spectra, canonicalized Theta, and generic forward simulation. Hold out algorithms, lineages, architectures and transformation families; verify exact permutation invariance on clones, then independent-seed functional prediction. Include rare synthetic trigger frequency, delayed effects, threshold margins and varying horizon. Use learned models and nontrivial decoys; don't expose privileged hidden progress labels.

Cost vector: all source and target forwards, primitive recurrent steps, backward passes, edit/reset/snapshot cost, bytes read/transferred (weights/activations), encoder training FLOPs, wall time and peak memory, final serialized code size and recipient execution cost. Report Pareto curves at fixed cost and reliability gates, including source pretraining amortization across N targets. Use matched output interfaces, count equivalence/counterexample oracle costs. No claim that internals always win; an exact executable black-box interface may suffice extensionally, while internal edits change the observable counterfactuals and can identify otherwise equivalent mechanisms.

GMN/NFN address specified permutation symmetry but do not ensure independent seeds or different architectures implementing the same function have equal codes. The prior census found canonicalization improved Theta same-algorithm retrieval only from 0% to 1.1%, despite correcting reorderings. New encoders must earn behavioral advantages beyond symmetry. No trained GMN/NFN test yet.
