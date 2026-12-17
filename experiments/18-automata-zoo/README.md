# Phase 18: procedural automata zoo — results

Protocol frozen at 6dcbabd54fb295e6cdf6a5d6646db289748c5d78. Five generators, 3 seeds/family, nominal four states, 3 architectures. Train permutation and random map, dev affine (no reader tuning), hold out reset and shift. Observable outputs at every prefix, no semantic state labels. 34/45 qualified: each of five families RNN 3/3 and GRU 3/3; transformer perm/map/affine/reset/shift = 0/1/0/0/3 of 3 each. All checkpoints retained. Exact all 256 length-eight histories (all prefixes) plus 256 random length-sixteen histories, not universal equivalence. 16,972,800 training token positions / 998400 forwards, backward work additional; 67 qualification audits = 445952 positions / 34304 forwards. Includes learned BOS; transformer token positions are not comparable FLOPs. No exact isomorphisms among selected machines or initial-state language duplicates across train/test. Generator families have overlapping theoretical support, e.g. a reset map can occur as a random map; next enforce structural exclusion across splits.

## Frozen reader

Seven short futures (empty and all words of lengths 1/2); behavior arm observes binary outputs, hidden arm adds normalized endpoint distances, cosine similarities of differences, norms and variance summaries. No family/architecture ID. Labels from observed outcomes: equivalence under all words length <=4, predict eight length-3 outputs. 96 histories/model, pair labels balanced, no reference filtering in source, test audit checks observed future vector vs symbolic reference. All 3264 main histories valid. ExtraTrees 64 trees depth12 min leaf2 fixed, no per-family tuning. Source 13 qualified models, 453198 positions / 38688 forwards / 2189088 bytes hidden + signs vs 38688 signs only. Diagnostic test cost separately 520901 positions / 44640 forwards. 6 machine clusters in main test, 3 per family; architecture replicates not independent. Bootstrap 10000 resamples, descriptive percentile intervals, no multiplicity correction.

### Transfer matrix: hidden minus learned behavior future-bit accuracy, machine-macro percentage points [95% interval]

| source | reset | shift |
|---|---:|---:|
| permutation | +1.78 [0.13,3.06] | +10.78 [8.20,15.41] |
| random map | +3.73 [-7.16,9.31] | -1.87 [-7.68,1.91] |
| both | -0.15 [-3.84,2.47] | +3.86 [-9.94,13.63] |

Architecture matrix same metric, both source families; rows source architecture, columns target:
| | RNN | GRU | Transformer |
|---|---:|---:|---:|
| RNN | +2.37 [-4.41,8.49] | +2.04 [-3.45,7.83] | +2.56 [-19.01,14.19] |
| GRU | -1.71 [-8.57,3.82] | +0.59 [-7.73,9.05] | +3.99 [-7.29,13.93] |
| Transformer | -1.00 [-9.11,7.16] | -0.39 [-8.85,8.72] | 0 [0,0] |

Transformer source is only one qualified model; target transformer only shift family. Positive family deltas are not operational wins: all learned arms across all cells score zero complete unseen length-3 vectors. Full source pooled model-macro bit accuracy 42.68% behavior vs 44.94% hidden, machine-macro delta +1.86 [-4.14,7.90]. Pair balanced accuracy 80.73% behavior vs 83.44% hidden, machine-macro delta +3.39 [0,10.16]. Both pair AUC 1.0; direct exact equality of seven short output observations is 100% balanced accuracy on all 15 held-out models. This is a floor/ceiling control, not a representation win.

## Accumulation

Nested fixed source machine order (seed then family), all qualified replicas:
| machines | models | future bit behavior | future bit hidden | pair balanced behavior | pair balanced hidden |
|---:|---:|---:|---:|---:|---:|
|1|2|.3222|.3439|.7766|.8161|
|3|7|.3788|.3751|.8073|.8258|
|6|13|.4268|.4494|.8073|.8344|
Future exact remains 0. One nested ordering, no reliable internal-access accumulation advantage. Both improve with source count, not a demonstrated marginal-cost reduction.

## Goal search

120 paired queries across 15 models, 8 each; 48 begin already at goal, 72 nontrivial; mean shortest reference distance .7. Goal is 15-bit observable signature up to length3, supplied to solver; all success verified using native observations and reference. Search 512 replayed token positions cap, same probe and verification protocol all arms, hidden ranker predicts child short output pattern via length3 parent forecast. Exact observed and symbolic success agree.
| arm | success | mean positions | sequence forwards | logical bytes |
|---|---:|---:|---:|---:|
| BFS | 97.5% |198.02|22.91|22.91|
| learned behavior |92.5%|187.43|21.40|21.40|
| learned hidden |92.5%|187.43|21.40|3187.27|
Nontrivial success BFS 95.83%, both learned 87.5%. Hidden and behavior choose identical paths. Hidden-BFS machine-macro delta -4.17 pp [-8.33,0]; hidden-behavior zero. No cost win.

## External-to-zoo parity check

Ten previous phase15 RNN/GRU parity teachers, one previously studied 8-state computation, unchanged frozen reader. 951/960 histories pass complete future audit; 9 excluded. Direct short equality 100%. Learned pair balanced 93.24 vs 93.40%, future bit 46.59 vs 50.03%, exact future 0 both. This is an out-of-zoo checkpoint check, not an independent standard benchmark or independent computation population; external search not run. External cost code includes one fictitious BOS per query, subtract one position per forward for actual old-model transitions. Standard external checks pending: Tomita grammars (https://arxiv.org/abs/1801.05420), LearnLib / automata.cs.ru.nl Moore and Mealy benchmarks, qualified census/CLRS.

## Difficulty audit and next gate

2000 symbolic draws (100 per family at each 4/8/16/32 states). No depth2 ambiguity at four states. Fraction of states sharing a depth2 signature with a behaviorally inequivalent state at n32: permutation .1897, map .2272, affine .3259, reset .9934, shift .0891. Maximum distinguishing depth n32: 4,4,10,17,3 respectively. Scale to 8/16/32/64 and include same-short-fingerprint hard-negative stratum, report all unconditioned and conditioned results; use fixed disjoint generator grammar and canonical/minimal language dedup, hold out size and horizon, output-label complement and action-relabeling augmentation, compare exact behavior fingerprint, active automata learning and calibrated ranker. Choose nontrivial goal distance strata before training; count queries/bytes/steps and pretraining. Require positive machine/family-cluster CI on meaningful outcome, not only weak baseline bit-level improvements. No positive success gate passed in this pilot.

Local archive automata-zoo-study.tar.gz includes all 45 new checkpoints, 10 prior external checkpoints, Python scripts, full transfer/accumulation/search results and qualification ledger. This GitHub commit contains report, not checkpoint archive. Reader extraction restart optimized signature lookup only; no policy or feature changes after held-out results. CPU run, no census retraining.
