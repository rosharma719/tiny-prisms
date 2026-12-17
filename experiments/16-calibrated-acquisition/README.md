# Phase 16 results: calibrated search, flattened-output control, unpaired writing

Protocol committed before fresh training and evaluation: 2126cc8d2b07148c458f752e042b49ff8673d7a6. Primary cost is actual recurrent transitions including failed work and cache misses, primary endpoint 8192 steps, secondary 2048. Logical observation bytes and continuation forward calls separate. The protocol fixed four new seeds per architecture but also requested five qualified per architecture; this was an inconsistent sample-size choice, so the run is an underpowered preregistered pilot, not a confirmatory pass.

## Fresh H16 teachers

64 units, terminal BCE, same hard-negative recipe as phase 15, seeds 501–504 per architecture, max 3600 updates. RNN all four pass at 1200; GRU 501/503/504 pass at 1200, GRU 502 fails with 2 false positives and no false negatives after 3600. All successful teachers accept exactly one of 65536 strings. Training 73,728,000 recurrent steps / 4,608,000 sequence forwards (includes mining; backward work additional); qualification 10,485,760 steps / 655,360 forwards, 2,621,440 float32 output bytes. Prior H16 models not used to fit readers or score this test.

## Calibration

H12 source groups <=108 (10 teachers) fit class-balanced gradient boosting; >=111 (5 teachers, all GRUs) fit a logistic calibrator from raw log-odds and normalized depth. Terminal outputs supply the successful-future target; no progress labels. Calibration and diagnostic reweight sampled negatives to represent uniform prefixes within each depth, equally weighting depths. Not calibration on the search-induced queue distribution. Every arm costs 907,920 source transitions / 80,700 sequence forwards; full-logit hidden 5,253,360 bytes, logit-only 322,800; sign-flattened hidden 5,011,260 bytes, sign-only 80,700. These are per-arm costs including calibration acquisition, not costs for a joint implementation that reuses source traces. Target exhaustive audit cost reported in raw ledger separately, not in search cost.

Fresh target mean over seven teachers:

| Interface/reader | Raw AUC | Cal AUC | Raw Brier | Cal Brier | Raw log loss | Cal log loss |
|---|---:|---:|---:|---:|---:|---:|
| Full hidden+logits | .9302 | .9294 | .07060 | .05314 | .2118 | .1780 |
| Full logits | .8714 | .9178 | .16275 | .05410 | .5010 | .1817 |
| Sign hidden+outputs | .9234 | .9028 | .08549 | .05721 | .2658 | .1905 |
| Sign only | .8983 | .9129 | .34092 | .05587 | 1.0622 | .1831 |

Calibration reduces Brier/log loss, but still overpredicts liveness (.108–.119 average vs .0769 prevalence). Source calibration uses GRU-only held-out lineages, a limitation. Weighted AUC is not directly comparable to phase 15's sampled-prefix AUC; depth alone is informative, so do not claim this is within-depth discrimination.

## Search

Sign-flattening replaces every accessible prefix logit with +/-1 while preserving sign and hidden dynamics; not an independently trained flat-margin teacher, and not a terminal-only interface (prefix signs may leak information). Train and calibrate separate readers for each interface. All cached policies have the same continuation API; cache stored teacher-side, charge 1 recurrent step and continuation forward per miss, full logits 4 bytes, signs 1 byte, hidden vector 256 bytes. Calibrated queue uses log posterior odds minus log uniform-prefix prior odds plus .12*depth; original queue log raw score plus .12*depth. Report actual steps up to first success or exhaustion; cached hill 8 restart-seed runs per teacher, deterministic learned policies one per teacher. All exact recovery confirmed by terminal acceptance of a qualified teacher.

| interface | policy | 2048 success | 8192 success | 8192 mean steps/forwards | 8192 bytes |
|---|---|---:|---:|---:|---:|
| full | raw hidden | 3/7 | 6/7 | 2970 | 583856 |
| full | calibrated hidden | 3/7 | 3/7 | 5037 | 724952 |
| full | raw logit | 2/7 | 2/7 | 6335 | 25342 |
| full | calibrated logit | 0/7 | 0/7 | 8192 | 32768 |
| full | cached hill | 18/56 | 46/56 | 4022 | 16086 |
| flat | raw hidden | 5/7 | 7/7 | 2147 | 437200 |
| flat | calibrated hidden | 0/7 | 0/7 | 8192 | 1107968 |
| flat | raw sign | 0/7 | 2/7 | 6985 | 6985 |
| flat | calibrated sign | 1/7 | 2/7 | 6381 | 6381 |
| flat | cached hill | 0/56 | 2/56 | 8149 | 8149 |

No confirmed cost win. Original hidden search is strong under sign-only interface, but reads far more bytes and pays source acquisition. Primary calibrated policy fails. Post-primary exploratory factorial diagnostic at 8192: calibrated probabilities with original queue solve 0/7 in all four interface/reader combinations. Uncalibrated scores with prior-corrected queue solve 4/7 full hidden, 4/7 flat hidden, 2/7 full logit, 2/7 flat sign. Thus absolute calibrated probabilities are not adequate queue priorities across depths. Next: fit within-depth ranks/conditional sibling likelihoods, calibrate on policy-induced prefixes with lineage folds including both architectures, learn expected remaining discovery cost, compare on new untouched teachers, count source and target costs. A richer terminal-logit black box remains strong.

## Unpaired state writing

Prior parity RNNs 401–405 as source; distinct parity GRUs with rotated seed pairing; three new majority GRUs 601–603 trained on terminal BCE, all exact on all histories length 1..6. Majority training 860,928 recurrent steps / 192,000 sequence forwards; qualification 92,844 steps / 16,380 forwards. Different output function, same last-three-bit register. Source/target discovery use disjoint random length-5 histories, independently acquired signatures (all suffixes length 0..3), no paired histories or supplied state bank. Held-out length-6 histories audited against symbolic reference. Nine of 1280 parity histories failed native audit; all 768 majority pairs valid. Per-pair bank costs at n=8/32/128 sampled histories per network: 3728/14912/59648 steps, 1360/5440/21760 forwards, 9536/38144/152576 bytes. Each budget reruns acquisition, no reuse; full audit and acceptance-dependent verification in raw ledger. Eight parity classes, six majority classes. Learned classifier on source signatures, recipient representatives selected from actual observed bank. Exact same-task signature matching, no cross-task matching without interface. Explicit cross-task mapping from parity signatures to majority signatures via shared register definition is privileged, not learned.

| task/arm | histories/network | coverage | read | accepted | end-to-end exact | precision conditional on read, coverage, acceptance |
|---|---:|---:|---:|---:|---:|---:|
| parity exact | 8 | 73.25% | 65.07% | 77.73% | 48.86% | 621/621 |
| parity exact | 32 | 100% | 97.09% | 100% | 97.09% | 1234/1234 |
| parity exact | 128 | 100% | 100% | 100% | 100% | 1271/1271 |
| majority shared interface | 8 | 74.48% | 63.28% | 65.36% | 51.17% | 339/339 |
| majority shared interface | 32 | 100% | 93.10% | 100% | 93.49% | 715/715 |
| majority shared interface | 128 | 100% | 100% | 100% | 100% | 768/768 |

Exact direct cross-task signature matcher abstains on every query at every budget; conditional precision undefined. Shared-interface majority can be correct even when parity read is wrong if both states merge under majority. No invalid symbolic signature observed in acquired banks; symbolic truth used for evaluation, not bank discovery. Bank acquisition counts prefix and suffix reads; audit cost separate. Not a blind learned cross-task alignment; next gate discover mapping from intervention algebra on unpaired systems, distinguish nonidentifiability and reject incompatible transition systems.

## Census retraining

Native zoo assets not available in this CPU runtime (upstream clone fails DNS); no repair run executed. Added atlas/codec/repair_teachers.py, using upstream pinned native JAX loss and checkpoint loader. Warm start each rejected checkpoint, mix 16/32/64 node sizes with 8/12/16 loop horizons, ground truth only, save latest/best on separate validation seed, evaluate original and selected repair on independent audit seed; no original checkpoint overwritten. Runner is untested in native runtime; do not mark any repaired teacher qualified until audit passes. Run with upstream dependencies and native checkpoints, preferably GPU.

Local archive calibrated-acquisition-study.tar.gz contains scripts, source inputs, fresh checkpoints, qualification and raw search/calibration/write/ablation ledgers. This commit contains report and protocol, not the full archive.
