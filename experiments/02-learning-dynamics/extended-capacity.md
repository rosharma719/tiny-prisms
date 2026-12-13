# Extended Stage 9 diagnostic: results

Preregistered in [section 1 of the preregistration](preregistration.md#1-extended-stage-9-diagnostic) (tag `iteration-2-prereg`). Conditions, metrics and decision rules were not changed after launch. The interpretation addendum was committed before any output was examined.

**Summary.** Stage 9's wide model failed because it was trained for too short a time. With 50,000 updates at the original weight decay, the 48-channel reasoner learned single-equation algebra and passed the proof gate in all three seeds. Stronger weight decay hurt instead of helping. Under the same protocol the 16-channel reasoner failed in all three seeds, 45 points below the wide model. That meets the preregistered criterion for a **candidate** capacity gap. The [tuned narrow baseline](#tuned-narrow-baseline-section-1b) did not close it: across four learning rates, 100,000 updates and three fresh confirmation seeds, no width-16 run sustained a pass, and every confirmation seed failed the gate. What separates the widths is mainly *whether and when a run escapes the initial chance-level plateau by discovering the algebra*. Released Theta-200M [encodes and reconstructs](#theta-reconstruction-feasibility-section-1c) these networks on CPU and preserves much, but not all, of their capability.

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

- **That width 16 cannot learn the task.** The learning rate (0.003) was selected at 1,100 updates on the original screen, not tuned for a 50,000-update horizon or for narrow models. Seed 2 was still improving when the budget ended. Confirming the gap needed a tuned narrow baseline (learning rate and a longer horizon). That baseline was preregistered and run afterwards; see [section 1b](#tuned-narrow-baseline-section-1b).
- **Anything about transfer.** The experiment qualified a learning gap under a specified regime. The small-to-large transfer comparison was outside its scope.

## Cost

Section 1: 1.63 CPU core-hours (1.46 at width 48 and 0.17 at width 16), against a cap of 6. Section 1b: 1.05 core-hours (sweep 0.85, confirmation 0.20), against its 4.37 ceiling, for 2.68 in total. Section 1c: 52 CPU seconds, against a cap of 1 core-hour. No run reached its 30 CPU-minute guard.

## Tuned narrow baseline (section 1b)

Preregistered in [section 1b](preregistration.md#1b-tuned-narrow-baseline-preregistered-2026-12-11-after-the-section-1-results) (tag `narrow-baseline-prereg`). Width 16, weight decay 0.01, 100,000 updates.

### Rate sweep (validation; seeds 0–2)

| Rate | Best worst-cell paired, by seed | Seeds reaching a first pass | Seeds sustaining a pass | Seeds reaching local algebra ≥ 90% (update) |
| ---: | --- | ---: | ---: | --- |
| 0.0003 | 6.2%, 6.2%, 5.5% | 0 | 0 | none |
| 0.001 | 33.6%, 8.6%, 14.8% | 0 | 0 | none |
| 0.003 | 86.7%, 93.8%, 87.5% | 1 (73,000) | 0 | 89,500; 26,500; 61,500 |
| 0.01 | 88.3%, 89.1%, 94.5% | 1 (82,500) | 0 | 19,000; 75,500; 39,000 |

For 0.003, the first-pass and algebra timings use the full trajectory, combining the section 1 trace with the resumed run; the best scores cover step 50,000 onward. No rate produced a sustained pass. 0.003 and 0.01 tied on first passes, and the tie-break (highest median best validation score, 89.1% against 87.5%) **selected 0.01**.

### Confirmation (rate 0.01, fresh seeds, held-out test)

| Seed | Worst-cell paired (test) | Local algebra (test) | Selected step | Trajectory |
| ---: | ---: | ---: | ---: | --- |
| 3 | 82.8% | 99.9% | 92,500 | Algebra ≥ 90% at 45,500; proofs still rising at 100k (validation 73%) |
| 4 | 7.0% | 9.4% | 17,500 | Never left chance |
| 5 | 7.8% | 9.4% | 13,500 | Never left chance |

**Preregistered outcome: "any other mix — unstable".** The gate failed in 3 of 3 seeds, and algebra was acquired in 1 of 3. Neither the "fails the gate but learns algebra" nor the "fails both" outcome holds in all seeds. Read seed by seed:

- **The original gap was not an optimization artifact** under the tested rates and horizon. No tuned width-16 run sustained a pass within 100,000 updates, more than twice the wide model's median 42,500 updates to its first pass. All three wide seeds learned the algebra by 13,000–22,000 updates.
- **The dominant failure is never discovering the algebra.** Across the six seeds run at rate 0.01, four learned it and two stayed at chance for all 100,000 updates. Every narrow seed that learned the algebra reached a best validation proof accuracy of 86–95%, but none sustained a pass. No seed failed in the reverse order (proofs without algebra).
- **Secondary (after selection; not used for any decision):** the sweep's seeds 0–2 at rate 0.01 scored 90.6%, 90.6% and 89.8% on test. Narrow runs that do escape the plateau get close to the gate within 100,000 updates.

**What this establishes.** Under these training conditions there is a robust empirical difference in *acquisition*. The wide model escapes the chance plateau reliably and early. The narrow model escapes it unreliably and late, and has not converged to a sustained pass by 100,000 updates. Stage 9's witness controls show the narrow model can *execute* the proof when given the algebra. This does not establish an expressivity limit, and it does not rule out other optimizers, schedules or initializations.

## Theta reconstruction feasibility (section 1c)

Released `weightspacelabs/theta-200M` (revision `1ca50ef`, frozen) encoded and decoded each checkpoint with validated LAPE vectors. The decoded weights were loaded back into the original architecture. Scores are validation only; the held-out test suite was not used.

| Checkpoint | Relative weight error | Cosine | Paired accuracy (original → rebuilt) | Local algebra (original → rebuilt) |
| --- | ---: | ---: | --- | --- |
| Width 48, seed 0, 4.3k updates (before) | 0.175 | 0.985 | 4.7% → 4.7% | 7.8% → 7.8% |
| Width 48, seed 0, 8.7k (onset) | 0.176 | 0.984 | 26.6% → 18.8% | 47.6% → 34.0% |
| Width 48, seed 0, 12.4k | 0.166 | 0.986 | 50.8% → 35.9% | 81.0% → 50.2% |
| Width 48, seed 0, 17.5k | 0.158 | 0.987 | 70.3% → 52.3% | 95.2% → 70.8% |
| Width 48, seed 0, 24.9k | 0.159 | 0.987 | 86.7% → 75.0% | 99.9% → 88.2% |
| Width 48, seed 0, 35.3k | 0.150 | 0.989 | 60.2% → 53.9% | 66.9% → 52.4% |
| Width 48, seeds 0/1/2, 50k (final) | 0.144–0.152 | 0.988–0.990 | 94.5/89.1/87.5% → 79.7/65.6/71.1% | 99.2/98.3/98.1% → 95.7/89.2/89.6% |
| Width 16, seed 0, 50k (failed) | 0.127 | 0.997 | 7.0% → 7.0% | 7.8% → 7.8% |
| Width 16, seeds 1/2, 50k (partial) | 0.120 / 0.096 | 0.997 | 77.3/56.2% → 64.1/46.1% | 92.4/79.3% → 73.6/59.4% |

- **Feasible on CPU.** All 12 checkpoints round-tripped. Total CPU time was 52 s, with a mean encode wall time of 1.3 s (3 threads, while the sweep shared the machine). That puts Track B's 1,000 checkpoints at roughly 1 core-hour, not the 6 estimated earlier.
- **Reconstruction preserves much of the learned function.** Rebuilt networks lose 6–24 points of paired accuracy and up to 31 points of local algebra; the loss is largest mid-acquisition. Per-tensor error is highest in the `algebra` and `deduction` heads, which raw-equation training never uses, and lowest in the propagation and proof layers.
- **Interpretation requires the noise control below.**

### Noise control (exploratory, authorized after the 1c results)

Each checkpoint's Theta residual R_t = W_Theta − W was compared, tensor by tensor, with two controls, using 10 draws of each:
- **Gaussian:** Gaussian noise rescaled to ‖R_t‖ exactly.
- **Shuffled:** R_t's own entries randomly permuted within the tensor. This keeps the error distribution but destroys its arrangement.

Output divergence is the mean binary KL between the original and perturbed proof outputs, over every node and witness of the validation suite. Implementation: `atlas/thetabridge/noise_control.py`; data: `runs/theta_feasibility/noise_control.parquet`.

| Checkpoint | Paired: original / Theta / Gaussian mean / shuffled mean | KL: Theta / Gaussian / shuffled |
| --- | --- | --- |
| w48 s0, 4.3k (before) | 4.7 / 4.7 / 4.9 / 4.8% | 0.024 / 0.008 / 0.012 |
| w48 s0, 8.7k (onset) | 26.6 / 18.8 / 24.4 / 19.9% | 0.030 / 0.013 / 0.020 |
| w48 s0, 12.4k | 50.8 / 35.9 / 47.8 / 33.8% | 0.033 / 0.014 / 0.025 |
| w48 s0, 17.5k | 70.3 / 52.3 / 64.7 / 52.7% | 0.023 / 0.011 / 0.018 |
| w48 s0, 24.9k | 86.7 / 75.0 / 79.6 / 79.4% | 0.013 / 0.006 / 0.006 |
| w48 s0, 35.3k | 60.2 / 53.9 / 60.9 / 50.6% | 0.022 / 0.014 / 0.020 |
| w48 s0/s1/s2, 50k | 94.5/89.1/87.5 → Theta 79.7/65.6/71.1; Gaussian 88.8/86.2/84.6; shuffled 90.2/85.5/84.4% | Theta 0.010–0.021; controls 0.003–0.005 |
| w16 s0, 50k (failed) | 7.0 / 7.0 / 6.2 / 6.5% | 0.003 / 0.007 / 0.006 |
| w16 s1, 50k | 77.3 / 64.1 / 35.5 / 41.3% | 0.017 / 0.066 / 0.055 |
| w16 s2, 50k | 56.2 / 46.1 / 44.3 / 45.7% | 0.020 / 0.033 / 0.032 |

**The result depends on width.**
- **Width 48: Theta damages the network more than matched noise.** Theta's output divergence exceeds all 10 Gaussian draws at 9 of 9 checkpoints, and all 10 shuffled draws at 8 of 9. Its proof accuracy is below every Gaussian draw at the 8 checkpoints after acquisition began, and below every shuffled draw at 24.9k and at the three 50k checkpoints (at 35.3k it beats them). The arrangement of Theta's errors is harmful here, not just their size.
- **Width 16: Theta damages the network less than matched noise.** Theta's divergence is below all 20 control draws at 3 of 3 checkpoints. For seed 1, Theta keeps 64% paired accuracy against 35–41% under either control.

**Exploratory observation (not replicated).** Mid-acquisition at width 48 (8.7k–17.5k updates), shuffled residuals do about as much damage as Theta, while Gaussian noise of the same norm does little. At the final checkpoints, both controls are benign. So the larger mid-acquisition loss tracks the *distribution* of perturbation values (the controls preserve per-tensor norm but differ in shape), not Theta's specific structure. Emerging mechanisms may be unusually sensitive to heavy-tailed perturbations. This comes from one run (seed 0) and is treated as a hypothesis.

The width dependence is from 3 independent width-16 runs and 3 independent width-48 runs (9 width-48 checkpoints, 7 of them from seed 0). Nothing here was preregistered.

## Reproduce

```sh
.venv/bin/python -m atlas.stage9.extended --widths 48 --workers 4 --tag width48
.venv/bin/python -m atlas.stage9.extended --conditions extended --widths 16 --workers 3 --tag width16
```

```sh
.venv/bin/python -m atlas.stage9.extended --rates 0.0003 0.001 0.003 0.01 --updates 100000 --resume-from extended --widths 16 --seeds 0 1 2 --name sweep --tag sweep16
.venv/bin/python -m atlas.stage9.extended --rates 0.01 --updates 100000 --widths 16 --seeds 3 4 5 --name confirm --tag confirm16
PYTHONPATH=. runs/emergence/theta-env/bin/python -m atlas.thetabridge.reconstruct
```

Traces are in `runs/stage9_extended/{width48,width16,sweep16,confirm16}.parquet` and `runs/theta_feasibility/reconstruction.parquet` (tracked). Checkpoints with optimizer state are in `runs/stage9_extended/checkpoints/` (untracked, checksummed in `RUNS_MANIFEST.sha256`).

**Deviation note.** The first run's writer kept only the columns present in the first row, which dropped `status`, `passed`, `depth` and `intervention`. No metric values were lost. The columns were restored deterministically: every run finished below its guard, `passed` follows from the gate, and per-cell rows are written in a fixed suite order. The writer was fixed before the width-16 run.
