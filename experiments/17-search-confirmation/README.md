# Phase 17 — fresh H16 confirmation and sibling-policy ablation

Protocol frozen at ff4f8e7fcc71bf3f41d329c096af6d4fd7d7daef before target training. All 16 fresh teachers qualified (8 RNN and 8 GRU, seeds 701–708, paired secrets); 132710400 training forward transitions, 18874368 qualification transitions, 1179648 qualification sequence forwards, 4718592 terminal float32 bytes. 18 exhaustive audits, no seed replacement. Prior phase-16 raw hidden reader and queue are primary; independent balanced calibration and sibling policies secondary. One cached continuation forward = one recurrent transition, all work in final batch counted. Logical bytes, not device traffic. CPU wall time from concurrent worker runs not hardware-neutral; hill cache storage was not logged, learned-policy cache sizes in raw ledgers.

## Primary

| Interface | Cap | Policy | Success | Mean actual steps/forwards | Mean bytes |
|---|---:|---|---:|---:|---:|
| full | 2048 | raw hidden | 6/16 | 1603.2 | 359821 |
| full | 2048 | raw logits | 2/16 | 1987.8 | 7951 |
| full | 2048 | cached hill | 34/128 | 1805.3 | 7221.2 |
| full | 8192 | raw hidden | 10/16 | 4626.8 | 888267 |
| full | 8192 | raw logits | 8/16 | 5791 | 23164 |
| full | 8192 | cached hill | 84/128 | 4855.8 | 19423.4 |
| sign | 2048 | raw hidden | 8/16 | 1571 | 344867 |
| sign | 2048 | raw signs | 0/16 | 2048 | 2048 |
| sign | 2048 | cached hill | 0/128 | 2046.4 | 2046.4 |
| sign | 8192 | raw hidden | 11/16 | 4018.6 | 754354.6 |
| sign | 8192 | raw signs | 0/16 | 8192 | 8192 |
| sign | 8192 | cached hill | 2/128 | 8116.1 | 8116.1 |

At full 8192 the paired teacher mean difference is -.03125; 10k bootstrap teacher CI [-.2422,.1719], secret-cluster CI [-.21875,.15625]. At sign 8192 difference .671875; teacher CI [.4297,.875], secret-cluster CI [.546875,.84375]. Eight secret clusters is small; descriptive percentile intervals, not a broad population guarantee. Full 2048 difference .109375, secret interval [-.0703,.3047]; sign 2048 difference .5, secret interval [.3125,.6875]. Primary superiority under full logits not confirmed. Restricted sign interface result replicates; the sign interface exposes prefix classifications, not only terminal binary outputs. Hidden access reads much more data. Primary hidden fit cost 605280 source steps, 53800 sequence forwards, 3502240 full or 3340840 sign bytes. No total cost win. Full 8192 RNN hidden 7/8 vs hill 52/64; GRU hidden 3/8 vs hill 32/64; prior GRU advantage does not replicate.

## Secondary: balanced calibration and evidence-ratio policies

Balanced H12 fit: 11 teachers, calibration: 4 (RNN and GRU seeds 102/104); 36 unique live-parent sibling decisions, reflected training pairs do not double independent N. Source labels derived from exhaustive observable terminal outputs. Uniform-depth prior-weighted Brier vs mean per-depth AUC and live-parent sibling ranking:

| Arm | raw within-depth AUC | calibrated within-depth AUC | raw Brier | calibrated Brier | raw sibling accuracy | fitted sibling accuracy | fitted sibling logloss |
|---|---:|---:|---:|---:|---:|---:|---:|
| full hidden | .8027 | .8027 | .08453 | .05056 | .6346 | .4615 | .7379 |
| full logits | .6156 | .3844 | .16581 | .05392 | .5577 | .4375 | .7120 |
| sign hidden | .7424 | .7424 | .09668 | .05243 | .6442 | .4423 | .7548 |
| sign only | .4858 | .4858 | .31619 | .05486 | .4663 | .4856 | .6917 |

The full-logit marginal calibrator actually inverts within-depth ranking. Calibration on both architectures is necessary but not sufficient; direct sibling probabilities generalize below chance in three arms. Path product compounds these errors. At cap 8192 hidden arms:

| Policy | Full solves | Full steps | Full bytes | Sign solves | Sign steps | Sign bytes |
|---|---:|---:|---:|---:|---:|---:|
| frozen primary | 10/16 | 4626.8 | 888267 | 11/16 | 4018.6 | 754355 |
| balanced raw | 12/16 | 4194.5 | 790026 | 11/16 | 4118.6 | 743063 |
| path log mass minus log remaining depth | 0/16 | 8192 | 2127744 | 0/16 | 8192 | 2101632 |
| sibling local log evidence ratio + depth | 1/16 | 8127.9 | 1123199 | 0/16 | 8192 | 1116672 |
| raw + half sibling log evidence ratio | 12/16 | 4050.5 | 767690 | 11/16 | 4130.6 | 740643 |

At cap 2048 balanced raw/hybrid both 7/16 full and 7/16 sign; path and pure sibling 0/16. Balanced raw/hybrid full cap8192 vs hill difference +.09375 with secret CI [-.046875,.25]; not primary, not a definitive advantage. Both solve the same teacher set; incremental hybrid steps decrease 3.43% on full but increase .29% on sign. All balanced logit-only policies at 8192: raw/hybrid 4/16 full, 0/16 sign; path/sibling 0/16 both. Source balanced fit 665808 steps/59180 forwards, calibration 242112/21520, extra sibling calibration 198624/16672. Hidden full bytes 3852464/1400896/140416; sign 3674924/1336336/90400. Extra sibling cost charged even if no generalization benefit. Calibration training in prior batch source split was GRU only; this split is mixed, but only four calibration models and two distinct secrets.

## Per teacher at 8192

Columns: kind seed, primary full hidden, primary sign hidden, full hill successes out of eight, sign hill successes out of eight, secondary full balanced raw/hybrid, secondary sign balanced raw/hybrid. 0/1 deterministic success.

```
gru 701 0 1 8 0 1 1 0 0
gru 702 0 0 1 0 0 0 0 0
gru 703 1 1 8 1 1 1 1 1
gru 704 1 1 3 0 1 1 1 1
gru 705 1 1 2 0 1 1 1 1
gru 706 0 0 3 0 1 1 1 1
gru 707 0 0 3 0 0 0 0 0
gru 708 0 0 4 0 0 0 0 0
rnn 701 1 1 6 0 1 1 1 1
rnn 702 1 1 5 0 1 1 1 1
rnn 703 1 1 8 1 1 1 1 1
rnn 704 1 0 8 0 0 0 0 0
rnn 705 1 1 8 0 1 1 1 1
rnn 706 1 1 6 0 1 1 1 1
rnn 707 1 1 8 0 1 1 1 1
rnn 708 0 1 3 0 1 1 1 1
```

## Interpretation and next gates

A* analogy is useful but ordinary A* assumes a known goal test and an admissible remaining-path cost; depth is not expected discovery cost. In our setting the frontier consists of mutually exclusive candidate subtrees, and failed probes change conditional probabilities. Learn probability of success under a fixed subtree rollout budget and expected cost of that rollout on policy-induced data. For disjoint exhaustive tests with fixed costs, sorting by probability/cost minimizes expected discovery cost; partial search and shared prefix caches require a more general value-of-information model. Test limited discrepancy/backtracking and direct sibling preference training on older H16 bank, group split by secret and architecture, use all wrong siblings and search-induced dead parents, avoid fitting on fresh confirmation bank. Use direct rank objectives and a monotone or rank-preserving calibration as control. Count data collection including outcomes of failed rollouts. Next confirmation needs new untouched teacher seeds. Add random cached leaf traversal as restricted-interface behavioral baseline. No actual neural census work in this phase.

Local bundle search-confirmation-study.tar.gz contains all 16 new checkpoints, 15 source checkpoints, runnable scripts and complete primary/secondary JSON ledgers, qualification CSV, README. GitHub commit records aggregate/per-teacher outcomes and protocol, not full checkpoint archive. Parallel secondary target audit initially OOMed; restarted with exhaustive outputs in 2048-row chunks; no policy changes or target tuning. Primary completed before restart. Logical costs invariant to chunking, batch count changes. The source calibration is still small and not on policy-induced data.