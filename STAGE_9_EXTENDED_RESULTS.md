# Extended Stage 9 diagnostic: results

Preregistered in [ITERATION_2_PLAN.md, section 1](ITERATION_2_PLAN.md#1-extended-stage-9-diagnostic) (tag `iteration-2-prereg`). Conditions, metrics and decision rules were not changed after launch. The interpretation addendum was committed before any output was examined.

**Summary.** Stage 9's wide model failed because it was trained for too short a time. With 50,000 updates at the original weight decay, the 48-channel reasoner learned single-equation algebra and passed the proof gate in all three seeds. Stronger weight decay hurt instead of helping. Under the same protocol the 16-channel reasoner failed in all three seeds, 45 points below the wide model. That meets the preregistered criterion for a **candidate** capacity gap, which still needs confirmation against tuned narrow baselines.

## Width 48

Worst-cell paired exact accuracy on the Stage 9 confirmation test suite, at the checkpoint selected on validation. The gate is ≥ 90% in every seed.

| Condition | Updates | Decay | Seed 0 | Seed 1 | Seed 2 | Local algebra (test) | Gate |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `reproduce` | 1,100 | 0.01 | 6.2% | 6.2% | 6.2% | 9.4% in each seed | Fail |
| `extended` | 50,000 | 0.01 | **93.8%** | **92.2%** | **93.0%** | 99.7%, 99.8%, 99.8% | **Pass, 3/3** |
| `decay0.1` | 50,000 | 0.1 | 98.4% | 7.0% | 7.0% | 100%, 9.4%, 9.4% | Unstable, 1/3 |
| `decay1.0` | 50,000 | 1.0 | 6.2% | 6.2% | 7.0% | ≤ 9.4% | Fail |

Local algebra accuracy is exact witness-set accuracy at nodes one present edge from the source. Chance is about 9%.

## Width 16 (the `extended` condition, run as preregistered)

| Seed | Worst-cell paired | Local algebra | Selected step | Trajectory |
| ---: | ---: | ---: | ---: | --- |
| 0 | 7.8% | 9.4% | 15,500 | Never left chance |
| 1 | 81.2% | 97.2% | 38,500 | Learned algebra; proof accuracy plateaued below the gate |
| 2 | 53.9% | 78.3% | 50,000 | Still rising at the end of the budget |

Mean worst-cell paired accuracy is 47.6% at width 16 against 93.0% at width 48, a 45-point gap that exceeds the 10-point criterion.

## Interpretation, using the preregistered table

- **Width 48, `extended`: learns algebra and passes.** The original 1,100-update budget was insufficient. Every seed stayed at chance until roughly 5,000–10,000 updates, then improved abruptly, and algebra led proof accuracy (seed 0 at 10k updates: algebra 49%, proofs 31%; at 20k: 89% and 73%).
- **Width 48 passes, width 16 fails: a candidate capacity gap.** Under this fixed budget and learning rate, narrow models acquire the capability later, less reliably, or not at all. Stage 9's witness controls showed that a 16-channel model can *execute* the proof once algebra is supplied. So the gap concerns *acquiring* the capability, not representing it.
- **Weight decay.** Unlike classic grokking, stronger decay delayed or prevented acquisition. Training streams fresh data, so there is no memorized solution for regularization to remove. At decay 1.0, total weight norm stayed between 12 and 29, against about 100 under `extended`.

## What this does not establish

- **That width 16 cannot learn the task.** The learning rate (0.003) was selected at 1,100 updates on the original screen, not tuned for a 50,000-update horizon or for narrow models. Seed 2 was still improving when the budget ended. Confirming the gap needs a tuned narrow baseline (learning rate and a longer horizon), which this plan did not authorize.
- **Anything about transfer.** The small-to-large transfer comparison remains unauthorized. Running it would need a new proposal.

## Cost

1.63 CPU core-hours in total (1.46 at width 48 and 0.17 at width 16), against a cap of 6. No run reached its 30 CPU-minute guard.

## Reproduce

```sh
.venv/bin/python -m atlas.stage9.extended --widths 48 --workers 4 --tag width48
.venv/bin/python -m atlas.stage9.extended --conditions extended --widths 16 --workers 3 --tag width16
```

Traces are in `runs/stage9_extended/width48.parquet` and `width16.parquet` (tracked). Checkpoints with optimizer state are in `runs/stage9_extended/checkpoints/` (untracked, checksummed in `RUNS_MANIFEST.sha256`).

**Deviation note.** The first run's writer kept only the columns present in the first row, which dropped `status`, `passed`, `depth` and `intervention`. No metric values were lost. The columns were restored deterministically: every run finished below its guard, `passed` follows from the gate, and per-cell rows are written in a fixed suite order. The writer was fixed before the width-16 run.
