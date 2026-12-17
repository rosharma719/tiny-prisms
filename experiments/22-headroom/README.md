# Phase 22 — headroom and fair learning

Protocol fdd9d6186d6a2b239c51c3ba6898959291cf5550. Exploratory reuse of phase21 target machines, not fresh confirmation. All six original source machines retained.

## Architecture
Fit input-conditioned linear recurrent predictive-state realizations from 512 independent length64 access histories and one-symbol extensions; labels are 176 observable future outputs from reference oracle (symbolic lookup for efficiency, not direct state IDs or transition entries in fit). SVD basis and oblique scaled SVD basis, independently sampled training histories. Least squares transition matrices and output head, initial state via observed signature. All six fits rank16, cover16, pass every prefix of all length8 words and 256 mixed histories each at lengths24/40/128 (52224 decisions per fit). All three permutation machines now have qualified recurrent realizations; old failed RNNs remain failures. Pair linear-SVD with previously qualified GRU for perm20001/20003, with independent oblique realization for perm20002. Last pair is two variants of same linear architecture. Richer supervision AND architecture changed, not causal architecture-only result. Logical replay oracle cost 20,040,833 transitions and 270,512 binary observations per fit, six total 120,244,998 transitions /1,623,072 observations. No measured physical runtime claim. Source reader bank collection total 5,190,656 cached positions, 540672 endpoint forwards, 5,128,192 logical bytes (float64 linear state, float32 recurrent state), including all six machine pairs, 1518 eligible source ranking examples.

## Headroom
49 frozen descriptor features. Residual listwise ranker: 147 pair features derived from existing descriptor (log1p squared difference, absolute difference, mean), hidden32 tanh, bounded additive score correction ±2, initialized zero, AdamW 300 updates, lr .003, .05 residual-square regularization. Reference bank shared, independently sampled length24 query histories for target-supervised diagnostic (not guaranteed disjoint strings); 2128 support and 2061 valid covered target queries; no target fit in source-trained arms. Target-supervised diagnostic can learn bank/machine-specific geometry; not an information-theoretic ceiling.

Machine-macro direct accuracy, six prior target machines:
|arm|top1|top2|top3|
|---|---:|---:|---:|
|frequency|41.19|58.21|70.13|
|frozen relational|65.70|81.26|87.41|
|residual1|52.73|67.35|78.21|
|residual2|48.25|65.23|75.34|
|residual3|51.73|65.77|75.36|
|residual4|38.93|58.33|73.08|
|residual6|36.86|52.42|62.87|
|leave-one-target-machine-out|60.52|75.07|83.38|
|target-supervised|97.77|98.82|98.98|

Target-specific gain +32.06pp, six-machine descriptive bootstrap [25.79,38.88]; residual6 loss -28.85pp [-34.39,-23.45]; leave-one-target-out -5.18pp [-11.77,2.85]. Same target pairs and bank, not independent machine transfer. Full curves timed out after four targets; completed all six top-k and cap8 diagnostics. No complete full-budget accumulation curve in this phase. Repeated run vectorizes greedy entropy policy; floating-point ties may differ, not identical bit-for-bit.

Additional source-family-only shrinkage diagnostic: fit maps, validate permutations and vice versa; alpha in 0/.125/.25/.5/1 applied to additive correction, selection by source-family macro top1. CV accuracy 25.81/23.28/21.58/21.71/17.95%, selects alpha0. Target macro direct/8-step MAP: frozen 65.70/82.80, maps-only 39.51/61.92, perm-only 54.66/78.11, both (grouped order) 37.99/68.41, shrunk 65.70/82.80. This is a post-primary diagnostic with source-only model selection, not confirmation. Diversity is restored at computation level, but not identical architecture or supervision across families. No accumulation advantage.

## External
Rivest–Schapire register world documented at https://automatalearning.cs.ru.nl/BenchmarkMoore-RivestShapire1993/Description . Six bits, restrict actions to rotate left and flip visible bit (original also has rotate right), binary projection preserves frozen 49-feature descriptor. 64 distinguishable states, depth2 buckets of 8, uniform optimal endpoint-query cost 3+4+5=12 suffix transitions. Fit rank7 linear realization from 1024 sampled histories (40,080,001 logical replay positions, 540848 binary observations); train independent vanilla RNN and GRU with auxiliary observable rotate-future supervision (2,380,800 /1,331,200 token positions). GRU and linear pass length8/24/40/128 audit; RNN fails length40/128. All 512 sampled bank histories valid; 486 covered ambiguous cross-network queries, remaining 26 excluded. Frozen untrained descriptor, no external reader fit. Compare matched greedy frequency and exact finite-bank frequency DP. Pooled accuracy at caps 0,4,8,16: DP 30.86,43.42,69.75,100; matched greedy 30.86,46.09,69.34,100; relational 39.92,53.91,75.93,100. At8 DP and relational unique-correct both 4.73%; extra actual suffix steps 7.42 vs6.99, forwards 2.00 vs2.00. Full resolution DP/rel both11.755 steps,2.951 forwards, greedy11.749. Direction at8 linear-bank->GRU query 67.48 DP vs66.26 rel; GRU-bank->linear query72.08 vs85.83. One external machine, no meaningful cluster CI. Baseline logical observations one byte/sign; hidden 7*64*4 or7*7*8 bytes per query plus signs; bank per linear 432384 steps,145408 hidden+sign bytes; GRU432640 steps,503808 bytes; behavior45056 bytes each. Restricted external task adaptation, not full external suite. No verified cost advantage or total resource dominance.

Artifacts local headroom-external-study.tar.gz includes all scripts, six repaired models, external checkpoints, JSONs and phase21 original checkpoints; README documents reproduction. GitHub report/protocol only. CPU only; no Transformer/census retraining.