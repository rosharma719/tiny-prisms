# Longer-budget SADL comparison (completed)
December 14, 2026. Same eight-operation toy, same three leave-one-teacher-out folds, 16 support observations, supervised prototype readout into qualified frozen executor. One metamodel seed per fold. All six runs completed 1,000 updates. This is recognition/recombination of familiar primitives, not new operation acquisition. The readout uses training operation labels.

| Updates | Unregularized exact composition (%) | SADL exact composition (%) | Delta (percentage points) |
|---:|---:|---:|---:|
| 150 | 73.44 | 91.67 | +18.23 |
| 500 | 78.99 | 95.49 | +16.50 |
| 1000 | 93.23 | 99.31 | +6.08 |

At 1,000 updates the three fold results for unregularized JEPA are 94.27%, 97.92%, 87.50%; for SADL 98.96%, 99.48%, 99.48%. Mean operation identification at 1,000: 93.16% vs 99.41%. Mean upstream sample variation fraction at 1,000: 91.82% vs 91.25%, respectively; no evidence of severe common-component collapse. Measured cumulative wall seconds per fold at 1,000 updates (including periodic probe evaluations, excluding teacher feature construction): 14.25–14.73 without SADL, 18.88–19.37 with SADL. These are one-thread CPU timings, not matched-FLOP or accuracy-to-cost estimates. The advantage survives 1,000 steps, but shrinks, and may still be optimization speed; the 2,000-step and matched upstream-variance controls are not completed. Direct behavioral library matching remains 100%, so do not spend further GPU time optimizing this toy.

Reproduce by extracting this directory's reproduction.zip, copying the three teacher checkpoints from ../reproduction.zip into the extracted directory, then running `python long_probe.py 0 multi-jepa 1000` and `python long_probe.py 0 multi-sadl 1000` (repeat folds 1,2). All six JSON trajectories and logs included. The original four-view teacher comparison and full fidelity protocol are in the parent directory. No new CLRS/InterpBench target-family acquisition result: pretrained checkpoint access remains blocked in the sandbox.
