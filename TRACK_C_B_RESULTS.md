# Track C, Track B and positive-control confirmation results

Confirmatory results for `ITERATION_2_PLAN.md` sections 2 (Track C, including its plateau-escape and positive-control addenda) and 3 (Track B). These come from the frozen pipeline (tags `trackc-pipeline-frozen` and `modadd-prereg`), applied unchanged to fresh runs. No model, feature, penalty or column was changed after the confirmation data were generated.

## Verdicts

| Rule (preregistered) | Comparison | Result |
| --- | --- | --- |
| **Positive control**: T2 IBS within M2, best of F6/F7 ≥ 20% below best of F0–F5 | F7 0.0612 vs F4 0.0619 | **Fails** (1.1% lower) |
| **Track C**: T2 IBS within C1, best of F6/F7 ≥ 20% below best of F0–F5 | F7 0.1529 vs F2 0.1437 | **Not met** (mechanistic is 6% *worse*). Because the positive control failed, this is **inconclusive**, as preregistered |
| **Track B**: T1 AUROC within C1, best of F8/F9 ≥ 0.05 above best of F0–F7, Fraw, Frandom | F8 0.542 vs F2 0.643 | **Fails** (−0.10) |

Lower IBS is better; higher AUROC is better. Brackets below are run-level bootstrap 95% intervals (2,000 resamples).

## Confirmation data

| Condition | Setting | Runs | Reach A (algebra) | Reach B (proofs) | Steps to A (min / median / max) |
| --- | --- | --- | --- | --- | --- |
| C1 (primary) | width 16, lr 0.01, wd 0.01, 100k updates | 48 | 27 | 14 | 19.0k / 66.0k / 94.5k |
| C2 | width 48, lr 0.003, wd 0.1, 50k | 16 | 3 | 2 | 35.5k / 36.5k / 38.0k |
| C3 | width 48, lr 0.003, wd 0.01, 50k | 8 | 6 | 3 | 24.0k / 45.0k / 49.0k |
| M1 (control) | (a+b) mod 59, train fraction 0.33 | 24 | 13 grok | — | 16.0k / 17.8k / 19.5k |
| M2 (control) | train fraction 0.36 | 24 | 24 grok | — | 10.1k / 12.9k / 17.6k |

C1 behaves as calibration intended: escape is uncertain (27 of 48 runs) and its timing varies widely. C2 and C3 are small and are reported only as secondary.

## Positive control (modular addition)

| Set | T1 AUROC, M1 (secondary) | T2 IBS, M2 (primary) |
| --- | --- | --- |
| F0 configuration | 0.500 [0.50, 0.50] | 0.0855 [0.066, 0.114] |
| F1 geometry | 0.771 [0.61, 0.91] | 0.0654 [0.044, 0.094] |
| F2 optimization | 0.755 [0.64, 0.85] | 0.0739 [0.056, 0.096] |
| F3 activation | 0.832 [0.77, 0.88] | 0.0770 [0.053, 0.113] |
| F4 behavioral | 0.754 [0.68, 0.82] | 0.0619 [0.041, 0.091] |
| F5 F0–F4 | 0.814 [0.68, 0.93] | 0.0672 [0.051, 0.088] |
| **F6 mechanistic** (Fourier sparsity, restricted/excluded loss) | **0.982 [0.95, 1.00]** | 0.0681 [0.044, 0.100] |
| F7 F5 + F6 | 0.887 [0.78, 0.98] | 0.0612 [0.044, 0.086] |

T1 within M2 is undefined because every M2 run grokked.

The known grokking progress measures **separate runs that will grok from runs that won't**. F6 reaches AUROC 0.98, against 0.83 for the best baseline, an increase of 0.15. However, they **do not improve timing** among runs that all grok: on that, F4, which includes held-out accuracy, is as good as anything else. The primary criterion was about timing, so the control fails. A plausible explanation is that, at fixed train fraction and with full-batch training, timing is close to deterministic given the behavioral trace, which leaves little for mechanism to add. This is post hoc and is not a confirmed explanation.

**Consequence for the preregistered logic.** The positive control was meant to show that the T2 metric and pipeline can detect a mechanistic advantage where one is known to exist. They did not, so the T2 test could not detect such an advantage on the affine task either. The Track C null is therefore uninformative, not evidence against mechanistic forecasting. The secondary T1 result shows that the pipeline itself works, and that a mechanistic signal can be detected for the *whether* question.

## Track C and Track B (affine reasoner), primary condition C1

| Set | T1 AUROC (Track B) | T2 IBS (Track C) | T3 IBS (A→B, 27 runs) |
| --- | --- | --- | --- |
| F0 configuration | 0.506 [0.50, 0.52] | 0.198 [0.179, 0.216] | 0.277 |
| F1 geometry | 0.541 [0.39, 0.69] | 0.158 [0.125, 0.192] | 0.243 |
| F2 optimization | **0.643** [0.54, 0.74] | **0.144** [0.122, 0.166] | 0.251 |
| F3 activation | 0.641 [0.50, 0.77] | 0.148 [0.132, 0.165] | 0.245 |
| F4 behavioral | 0.571 [0.53, 0.63] | 0.157 [0.143, 0.171] | 0.287 |
| F5 F0–F4 | 0.508 [0.35, 0.67] | 0.154 [0.120, 0.189] | 0.251 |
| F6 mechanistic | 0.620 [0.51, 0.72] | 0.156 [0.126, 0.187] | 0.456 |
| F7 F5 + F6 | 0.506 [0.35, 0.67] | 0.153 [0.118, 0.188] | 0.249 |
| F8 Theta | 0.542 [0.42, 0.68] | 0.226 [0.197, 0.259] | 0.272 |
| F9 F7 + F8 | 0.533 [0.38, 0.68] | 0.147 [0.120, 0.175] | 0.246 |
| Fraw (PCA of raw weights) | 0.575 [0.49, 0.66] | 0.293 [0.258, 0.329] | 0.642 |
| Frandom (random-init Theta) | 0.511 [0.37, 0.64] | 0.364 [0.298, 0.435] | 0.239 |

**Track C.** No feature family forecasts the time to algebra much better than any other. Every non-Theta set beats step-only F0 (0.198), by 20–27%, and their intervals overlap heavily. Mechanistic features (probe decodability, Fourier concentration) add nothing over optimization statistics.

**Track B.** The released Theta embedding has essentially no information about whether a run will discover algebra: AUROC 0.54, with an interval that includes 0.5. It is indistinguishable from the random-init Theta control (0.51) and below the gradient and activation baselines. For timing (T2) it is worse than step alone. Adding Theta to F7 (giving F9) leaves both metrics unchanged within noise. This is a clean negative under the preregistered rule. It does not depend on the positive control, which applies only to Track C.

**T1 in general is weak.** Even the best set reaches only about 0.64 within C1, so whether a width-16 run escapes is largely unpredictable from its state at 2.5k–30k updates with these features. T3 (proofs following algebra) has 27 runs and wide intervals; F6 and Fraw overfit badly there. It is descriptive only.

### Secondary conditions (exploratory, small n)

- **C2 (16 runs, 3 escapes):** F3 activation gives T1 0.78 [0.71, 0.86]. F8 Theta gives 0.47.
- **C3 (8 runs):** intervals span most of [0, 1]. Not interpretable.

## What this does and does not show

- **Shown:** with these 16-d embeddings, the released Theta-200M embedding does not carry predictive information about future capability acquisition in this reasoner beyond chance or a random-init encoder. Combined with section 1c (Theta round trips damage emerging mechanisms more than matched noise does), Theta's representation of these small, out-of-distribution networks looks dominated by generic weight statistics rather than functional state.
- **Not shown:** that mechanistic measurements cannot forecast escape. The positive control showed that this T2 design cannot detect a known mechanistic advantage in timing. A fair test of mechanistic forecasting needs a target where the control passes, plausibly T1 (*whether*), where the control works strongly.
- **Generality rule.** Per section 2, a follow-up should broaden the question, not just rerun at larger scale. The natural next step is to preregister T1 as the primary target, with the positive control on M1, and test on a condition with genuinely uncertain escape. That would be a new preregistration, not a reanalysis of these data.

## Cost

| Item | Core-hours |
| --- | --- |
| C1 confirmation runs (48 × 100k, width 16) | ≈ 6.0 (seeds 124–147: 3.02; seeds 100–123 similar) |
| C2 (16 runs) | 1.14 |
| C3 (8 runs) | 0.57 |
| Positive-control confirmation (48 runs) | 0.64 |
| Confirmation features, both evaluations | < 0.05 |
| Theta encodings: 540 checkpoints × 2 encoders (Track B) | ≈ 0.3–1 (17.5 min wall, multithreaded) |

Track C total is within its 12-hour cap, and Track B is within 6. About 20 minutes of the C1 work was rerun after a stop and resume. Each run is deterministic from its seed, so this changes nothing in the results.

## Reproduce

```
.venv/bin/python -m atlas.trackc.forecast features --set confirmation
PYTHONPATH=. runs/emergence/theta-env/bin/python -m atlas.thetabridge.embed --set confirmation
.venv/bin/python -m atlas.trackc.forecast evaluate      # runs/trackc/confirmation_results.parquet
.venv/bin/python -m atlas.trackc.modadd evaluate        # runs/trackc_modadd/confirmation_results.parquet
```
