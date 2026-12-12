# Iteration 2 plan: how reasoning is acquired

**Status:** preregistration. Section 1 is frozen by the commit that adds this file, before any confirmatory run. Tracks A–D each freeze their operational details in a dated addendum, committed after that track's throughput calibration and before its confirmatory results are examined. Changes after a freeze are logged as deviations, never edited in place.

Iteration 1 (Stages 0–9, tag `iteration-1-final`) asked whether learned computation can be **moved** between networks. Iteration 2 asks whether the acquisition of reasoning can be **understood, predicted and accelerated**. We are not looking for applications of NoT and Theta. We are looking for properties of learning that these tools uniquely let us measure or exploit.

## What carries forward, stated at the strength the evidence supports

| Iteration 1 finding | Scope |
| --- | --- |
| Frozen specialists accelerated learning and supported novel compositions | Small procedural tasks; frozen reuse, not transplantation |
| Concept formation failed | Under the tested objectives |
| Weight transplantation was unreliable | Representational drift between hosts is the leading explanation |
| Fixed narrow training was the cheapest route to the Stage 8 gate | Workloads that fit the narrow network; no capacity gap was ever established |
| Supplying learned algebra let even a 16-channel graph reasoner pass the proof gate | The supplied specialist was trained with intermediate-step labels; the raw model was trained for 1,100 updates at default weight decay |

Stage 9 did **not** show that capacity is irrelevant. It failed to establish a capacity gap under the tested training regime. Section 1 checks that regime.

## 0. Housekeeping (done)

- Iteration 1 committed and tagged `iteration-1-final`.
- Aggregate metric tables (`runs/**/*.parquet`, ~2 MB) are tracked. Checkpoints, run databases and the Theta environment stay outside Git; `RUNS_MANIFEST.sha256` holds checksums for 980 run files. `ENVIRONMENT.lock.txt` pins the Python environment.
- No credentials are tracked (`.env` is ignored; pattern scan clean).
- [STAGE_9_PLAN.md](STAGE_9_PLAN.md) added as an explicitly retrospective document.
- Audit policy: a focused audit of the iteration 1 reports is required **before any publication claim**, not before iteration 2 work begins.

## 1. Extended Stage 9 diagnostic

**Question:** Did the wide raw-equation model fail because of training duration, because of regularization, or neither?

**Important difference from classic grokking.** Stage 9 draws a fresh batch every update, so there is no finite training set to memorize. Longer training here also means more data. A pass under extended training would show insufficient training, not grokking in the strict sense; the decay conditions test whether regularization speeds or enables it.

| Condition | Updates | AdamW weight decay |
| --- | ---: | ---: |
| `reproduce` | 1,100 | 0.01 (Stage 9 default) |
| `extended` | 50,000 | 0.01 |
| `decay0.1` | 50,000 | 0.1 |
| `decay1.0` | 50,000 | 1.0 |

**Fixed settings.** Width 48; seeds 0, 1, 2; learning rate 0.003 (the Stage 9 validation-selected rate); batch 32 graph pairs; the Stage 9 curriculum, validation suite (seed 92200) and confirmation test suite (seed 92500); 128 pairs per cell. Implementation: `atlas/stage9/extended.py`.

**Logged per run.**
- Validation every 100 updates to 2,000, then every 500, plus at each checkpoint step.
- At each evaluation: mean training loss since the last evaluation, worst-cell paired, exact and verdict accuracy, layerwise and total weight norms, estimated training FLOPs, CPU seconds.
- **Local algebra accuracy**: exact witness-set accuracy at nodes one present edge from the source. Each such node's target is exactly that edge equation's solution, so this measures the single-equation algebra the proof model has learned internally.
- Model and optimizer state at 32 log-spaced steps plus the final step (outside Git, under `runs/stage9_extended/`).

**Selection and test.** The checkpoint with the best worst-cell validation paired accuracy is scored once on the test suite.

**Verification already done.** `reproduce`, seed 0, matches the original Stage 9 tune trace exactly at all 11 validation steps (same seed, data and optimizer). At 1,100 updates its local algebra accuracy is 7.8%: the raw model had not learned single-equation algebra when Stage 9 stopped it.

**Calibration.** 5.8 ms per update at width 48 and 3.3 ms at width 16, single-threaded on an Apple M2; evaluation ≈ 0.05 s. Expected cost ≈ 1 core-hour for all width-48 runs.

**Cap.** 6 CPU core-hours in total (runs are single-threaded; core-hours are counted, not wall-clock). Each run also has a 30 CPU-minute guard. A run stopped by a guard is reported as **incomplete**, not negative.

**Decision rules.**

| Outcome | Interpretation | Next step |
| --- | --- | --- |
| A condition passes: all three seeds ≥ 90% worst-cell paired test accuracy | Stage 9's failure was the training regime | Repeat that condition at width 16, same seeds |
| Width 48 passes, width 16 at least 10 points lower (mean worst-cell) | A capacity gap exists under that regime | Report. The transfer comparison is **not** authorized by this plan; it would need a new proposal |
| Width 48 and width 16 both pass | No capacity gap; the bottleneck was training | Report; Stage 9's capacity framing is withdrawn |
| One or two seeds pass | Unstable | Report the instability; no width-16 run |
| No condition passes | Under these regimes, raw-equation acquisition fails at width 48 | Report as negative **for these regimes only** |

Secondary analysis (reported, no decision attached): whether local algebra accuracy rises before proof accuracy, and how total weight norm moves under each decay setting.

**Interpretation addendum (2026-12-11).** Added after the width-48 runs were launched and **before any of their output was examined**. It does not change the conditions, metrics or decision rules above. It splits the outcome by whether algebra itself was acquired. "Learns algebra" means test local algebra accuracy ≥ 90% at the selected checkpoint, in all three seeds.

| Outcome | Interpretation |
| --- | --- |
| Learns algebra and passes the proof gate | The original training duration or regularization was insufficient |
| Learns algebra but fails the proof gate | Combining algebra with deduction becomes the bottleneck |
| Does not learn algebra | Investigate representation, architecture and optimization before higher-order reasoning |
| Width 48 passes, width 16 fails | Candidate capacity gap; needs confirmation against tuned narrow baselines |
| Both widths pass | No capacity gap under the extended protocol |

## 1b. Tuned narrow baseline (preregistered 2026-12-11, after the section 1 results)

**Question.** Is the width-48 versus width-16 gap in [STAGE_9_EXTENDED_RESULTS.md](STAGE_9_EXTENDED_RESULTS.md) an optimization artifact, or a robust empirical gap in *acquiring* the capability? Stage 9's witness controls already show that width 16 can *execute* it. Even the strongest outcome here would show a learning gap under the conditions tested, not a limit on what a 16-channel model can represent.

| Learning rate | Updates | Seeds | Notes |
| ---: | ---: | --- | --- |
| 0.0003 | 100,000 | 0, 1, 2 | Fresh |
| 0.001 | 100,000 | 0, 1, 2 | Fresh |
| 0.003 | 100,000 | 0, 1, 2 | Resumed from the section 1 width-16 runs at step 50,000, with full model and optimizer state. The data stream is a deterministic function of (seed, step), and a smoke test reproduced the step-50,000 validation score exactly |
| 0.01 | 100,000 | 0, 1, 2 | Fresh |

**Fixed settings.** Width 16 and AdamW decay 0.01 (the configuration that succeeded at width 48). Batch, curriculum, validation and test suites are as in section 1. Evaluation grid: every 100 updates to 2,000, then every 500, plus 32 log-spaced checkpoints with optimizer state. For the resumed runs, checkpoint selection covers step 50,000 onward; earlier scores remain in the section 1 trace.

**Metrics.**
- Worst-cell paired proof accuracy.
- Local (single-equation) algebra accuracy.
- Updates and estimated FLOPs to the first validation pass (≥ 90% worst-cell paired), and to a *sustained* pass (≥ 90% at every later evaluation through 100,000).
- Acquisition order and timing: the first update at which validation local algebra reaches ≥ 90%, against the first proof pass.

**Rate selection (validation only).** Choose the rate with the most seeds reaching a sustained pass. Break ties by lower median updates to a sustained pass. If no seed sustains a pass at any rate, use the most seeds reaching a first pass, then the highest median best validation score.

**Confirmation.** The selected rate is run on fresh seeds 3, 4 and 5 for 100,000 updates. Each run is scored once on the held-out test suite at its validation-selected checkpoint. The gate is ≥ 90% worst-cell paired accuracy in all three seeds.

**Compute comparison.** A width-16 update costs about a third of a width-48 update in estimated FLOPs. A full 100,000-update width-16 run is about 1.8 TFLOPs, less than the 4.6–6.0 TFLOPs the wide model needed to reach its first validation pass. So "substantially more compute" cannot occur in FLOPs within this budget, and the outcome classes below use **updates**. FLOPs are reported alongside. Wide reference (section 1, `extended`): median 42,500 updates to the first validation pass.

| Outcome (confirmation seeds) | Interpretation |
| --- | --- |
| Passes 3/3 with median updates to the first pass ≤ 85,000 (2× the wide reference) | The original gap was an optimization artifact |
| Passes 3/3 with median updates > 85,000 | Width improves learning efficiency (in updates); the narrow model is still cheaper in FLOPs |
| Fails the gate but learns algebra (test local algebra ≥ 90%, 3/3) | Possible bottleneck in learning to compose algebra with deduction |
| Fails both | A robust empirical acquisition gap under the conditions tested |
| Any other mix | Unstable; report seed by seed |

**Cap.** At most 4.37 CPU core-hours for the sweep and confirmation together (the remainder of the section 1 cap). Calibrated at about 205 CPU s per 50,000 width-16 updates, the expected total is about 1.6 core-hours, so no scope reduction is needed. The 30 CPU-minute per-run guard still applies, and a guarded run is reported as incomplete.

## 1c. Theta encoding and reconstruction feasibility (not confirmatory)

A feasibility check that runs in parallel with 1b. It is kept separate from Track B's preregistered evaluation and makes no predictive claim.

- **Checkpoints:** width-48 `extended` runs before, during and after acquisition, plus the final states of failing width-16 runs.
- **Pipeline:** the released `weightspacelabs/theta-200M` (frozen) encodes each checkpoint with validated LAPE vectors, decodes it, and the reconstructed weights are loaded into the original architecture.
- **Measured:** encode and decode time; relative weight reconstruction error; worst-cell paired proof accuracy and local algebra accuracy of the reconstruction, against the original's.
- **Budget:** at most 1 CPU core-hour, counted separately from 1b.

## Three kinds of result, kept separate

| Result | What it tells us | Main tool |
| --- | --- | --- |
| **Predictability** | When a reasoning capability is likely to emerge | Theta, progress measures |
| **Mechanistic explanation** | Which internal changes are responsible for the emergence | Mechanistic interpretability |
| **Controllability** | Whether those changes can be deliberately accelerated, reducing training cost | NoT, weight-space interventions |

A predictive weight embedding can be scientifically useful without identifying anything causally responsible for generalization. Reports must say which of the three a result supports and must not let a result of one kind stand in for another.

## Generality rule

Modular arithmetic is the **calibration environment**, not the target. Any predictor or intervention that succeeds there is next tested on increasingly different forms of reasoning:

| Environment | Capability |
| --- | --- |
| Modular addition | Discovering a generalizing mathematical algorithm |
| Affine equations | Inverse reasoning |
| Permutation composition | Abstract relational structure |
| Logical deduction | Multistep inference |
| Induction from demonstrations | Discovering unfamiliar rules |

**Every successful result must motivate a more general experiment, not merely a larger one.** Before any increase in parameter count, a result must be tested for transfer across tasks, architectures, initializations and training regimes. A method that only accelerates modular addition is an optimization result, not a finding about reasoning.

## 2. Track C: predicting when reasoning is acquired

**Hypothesis.** Mechanistic measurements of an emerging circuit predict *when* generalization will occur better than ordinary optimization statistics do.

**Novelty boundary.** [Progress measures](https://arxiv.org/abs/2301.05217) already show that circuit formation precedes grokking in modular addition. The contribution here must be **forecasting time to acquisition, across tasks**, out of sample.

| Requirement | Preregistered proposal |
| --- | --- |
| Tasks | Modular addition (calibration and positive control), then the environment ladder above: affine equations, permutation composition, logical deduction, induction from demonstrations |
| Checkpoints | Saved for every run so that Track B can reuse them: log-spaced plus a regular grid, with optimizer state |
| Data regime | **Finite training sets** (unlike Stage 9). Vary training fraction, weight decay and seed so that time to generalization varies across runs, and some runs never generalize |
| Target | Remaining updates until sustained 95% held-out accuracy (≥ 95% at every later evaluation through the end of the fixed budget) |
| Prediction protocol | Features use only information available at the prediction step; several prediction steps per run |
| Baselines | Step, weight norm, norm trajectory, training loss, validation learning-curve extrapolation |
| Mechanistic features | Fourier sparsity, restricted and excluded losses, task-specific circuit measures. Fourier features are not assumed to be relevant outside modular addition |
| Model class | The same discrete-time survival model for every feature set, so that only the features differ |
| Primary metric | Integrated Brier score, with runs that never generalize treated as censored |
| Success | ≥ 20% lower integrated Brier score than the strongest non-mechanistic baseline |
| Generalization tests | Hold out whole training runs; then hold out entire task families |
| Compute cap | 12 CPU core-hours |
| Stop rule | Positive control fails (mechanistic features do not beat baselines on modular addition), or the cap is reached |

### Track C addendum: plateau escape (2026-12-11; frozen by its commit, before any confirmation data exist)

The section 1 and 1b results make **plateau escape** the central phenomenon of the iteration. The primary environment is the affine algebra-proof task (Stage 9 task C). Modular addition is the calibration environment and positive control. Every run passes through up to two observable transitions, and they are forecast separately:

> **Chance plateau** → *Transition A: discover algebra* → **Algebra acquired** → *Transition B: integrate it into proofs* → **Proof reasoning acquired**

**Event definitions (validation suite, evaluated on the run's grid).**
- **A:** the first evaluation with local algebra accuracy ≥ 90%.
- **B:** the first evaluation with worst-cell paired accuracy ≥ 90%.

A run that has not reached an event by the end of its budget is right-censored there. Censoring is administrative only (a fixed budget per condition), so the integrated Brier score needs no censoring weights.

**Targets.**

| ID | Prediction made at | Target | Metric |
| --- | --- | --- | --- |
| T1 | Each prediction step k, for runs with A not yet reached | Whether A occurs by the end of the condition's budget | AUROC |
| T2 (**Track C primary**) | Each prediction step k, for runs with A not yet reached | Updates until A | Integrated Brier score over the remaining budget, on a 2,500-update grid |
| T3 | The checkpoint at which A occurs | Updates from A until B | Integrated Brier score |

Prediction steps k are 2,500, 5,000, 7,500, 10,000, 15,000, 20,000 and 30,000. Only information available at k is used.

**Feature sets.** Every set includes the configuration features (F0), and every set is fitted with the same model.

| Set | Features |
| --- | --- |
| F0 configuration | Step, width, log learning rate, weight decay |
| F1 geometry | Per-tensor Frobenius norm, spectral norm, stable rank, effective rank (`atlas/trackc/features.py`) |
| F2 optimization | Loss and per-tensor gradient norms on a fixed probe batch; training-loss level and slope over the last three evaluations |
| F3 activation | Guard-layer and payload statistics over the full equation grid: mean, active or saturated fraction, effective rank |
| F4 behavioral | Validation local algebra and paired accuracy at k, their best so far, slopes over the last three evaluations, and a linear extrapolation of local algebra to 90% (this is the learning-curve extrapolation baseline) |
| F5 combined non-mechanistic | F0–F4 |
| F6 mechanistic | Linear decodability of x and of y − b from guard and payload representations, on held-out (b, y) pairs; Fourier concentration of the first guard layer over F11 (additive characters for b and y, multiplicative for a) |
| F7 | F5 + F6 |
| F8 Theta | Frozen Theta-200M embedding (section 3 protocol), reduced to 16 dimensions by PCA fitted on discovery data |
| F9 | F7 + F8 |
| Control | F8 computed with a randomly initialized Theta of the same architecture |

The probe folds hold out whole (b, y) pairs. With random folds, intermediate quantities could be decoded by memorizing the 121 (b, y) combinations, and the probes scored high before any training. A probe for a⁻¹ was dropped for the same reason: with only 10 values of a, it cannot be tested on held-out inputs.

**Forecasting model.**
- **T1:** logistic regression.
- **T2 and T3:** a discrete-time hazard model, logistic regression on (features at k) plus one indicator per 2,500-update interval since k.
- **Shared settings:** L2 penalty chosen from {0.01, 0.1, 1, 10} by 5-fold cross-validation grouped by run on discovery data only, and features standardized with discovery statistics. The fitted models are frozen before any confirmation data are read.

**Data.**
- **Discovery** (model fitting and every design choice): all existing trajectories in `runs/stage9_extended/`, 30 runs over 10 conditions, using their log-spaced checkpoints between 2,000 and 30,000 updates.
- **Confirmation** (evaluation only): fresh seeds, sized from calibration, with checkpoints every 2,500 updates, generated blind (`--quiet`: no outcomes printed).

| Condition | Seeds | Budget | Purpose | Calibrated cost |
| --- | --- | ---: | --- | ---: |
| C1: width 16, rate 0.01, decay 0.01 | 100–147 (48 runs) | 100,000 | **Primary.** Escape is uncertain (4 of 6 in discovery) | ≈ 3.6 core-hours |
| C2: width 48, rate 0.003, decay 0.1 | 200–215 (16 runs) | 50,000 | Escape uncertain at width 48 (1 of 3) | ≈ 2.9 |
| C3: width 48, rate 0.003, decay 0.01 | 300–307 (8 runs) | 50,000 | Escape certain, timing varies; supplies T3 events | ≈ 1.3 |

**Evaluation.** Every metric is computed **within condition**, so a forecaster cannot succeed by recognizing width or learning rate. The primary result is T2 within C1. C2 and C3 and the pooled metrics are secondary. Uncertainty is shown with run-level bootstrap intervals (2,000 resamples).

**Decision rules.**

| Track | Success criterion |
| --- | --- |
| C | T2 integrated Brier score within C1: best of F6 and F7 is ≥ 20% lower than the best of F0–F5 |
| B | T1 AUROC within C1: best of F8 and F9 exceeds the best non-Theta set (F0–F7), PCA of raw weights, and the random-Theta control by ≥ 0.05 |

**Positive control (modular addition).**
- **Setup:** grokking with finite training sets of varied size, weight decay and seed.
- **Event:** sustained ≥ 95% held-out accuracy.
- **Mechanistic features:** Fourier sparsity of the embeddings, plus restricted and excluded losses.
- **Rule:** the same pipeline and success criterion as above, frozen in its own addendum before its confirmation runs. If the positive control fails, a *negative* affine result is reported as **inconclusive** (the pipeline may be at fault); a positive affine result still stands.

**Positive-control addendum (2026-12-11; frozen by its commit, before its confirmation runs exist).** Implementation: `atlas/trackc/modadd.py`.

| Element | Frozen choice |
| --- | --- |
| Task | (a + b) mod 59 over the full 59 × 59 table; a random train split per seed, with the rest held out |
| Model | Shared 128-d embedding for a and b, concatenated, then a 256-unit ReLU layer and a 59-way readout. AdamW, rate 1e-3, betas (0.9, 0.98), weight decay 1.0, full batch, 20,000 steps |
| Event | Grokking: the first evaluation (every 100 steps) from which held-out accuracy stays ≥ 95% through step 20,000 |
| Calibration | Seed-to-seed variation exists at fixed settings: train fraction 0.32 grokked in 1 of 6 seeds within 20k steps; 0.35 grokked at 12.4k–15.6k; 0.38 at 9.0k–12.3k. About 45 CPU s per run |
| Discovery | Train fractions 0.32, 0.35, 0.38 and 0.45 × seeds 0–5 (24 runs), used for fitting and penalty selection |
| Confirmation | **M1:** fraction 0.33, seeds 100–123 (escape uncertain). **M2:** fraction 0.36, seeds 200–223 (timing varies) |
| Prediction steps | 2,000, 4,000, 6,000, 8,000, 10,000 and 12,000, among runs not yet grokked |
| Feature sets | F0–F7 as in Track C, adapted to this model. F0 is step, train fraction and decay. F4 uses train and held-out accuracy (the held-out accuracy in the trace is the behavioral progress signal). **F6** is Fourier sparsity of the embedding (top-6 frequency power share and spectral entropy), plus restricted and excluded training losses using the top-6 embedding frequencies ([Nanda et al. 2023](https://arxiv.org/abs/2301.05217)) |
| Models and metrics | Identical to Track C: logistic regression for T1, the discrete-time hazard model for T2, the same penalty grid and grouped CV on discovery, and run-level bootstrap |
| Positive-control criterion | T2 integrated Brier score **within M2**: the best of F6 and F7 is ≥ 20% lower than the best of F0–F5. T1 AUROC within M1 is secondary |

If the positive control fails, a negative affine Track C result is reported as inconclusive, as stated above. Theta is not used in the positive control.

**Budget.** Confirmation runs ≈ 7.8 core-hours; positive control ≤ 2; features and analysis < 0.5. Total ≤ 12. Theta encoding of the Track B prediction checkpoints counts against Track B's 6 core-hours: about 800 checkpoints at about 4 CPU s each (≈ 1 core-hour), within its initial cap of 1,000.

**Exploratory only (never confirmatory):** whether emerging mechanisms are unusually sensitive to perturbation (the section 1c noise-control observation).

**Corrections and implementation record (2026-12-11, before any confirmation data were analyzed).**
- **Discovery count corrected.** The discovery data are **24 distinct runs in 7 conditions**, not 30 in 10. The `reproduce` runs are prefixes of the width-48 `extended` runs, and the 50k width-16 `extended` runs are the first half of the resumed `sweep-lr0.003` runs, so these are merged. 10 discovery runs reach Transition A and 5 reach B.
- **Pipeline frozen.** `atlas/trackc/forecast.py` (models, metrics, within-condition evaluation, bootstrap) and `atlas/thetabridge/embed.py` (released and random-init Theta embeddings) are frozen by this commit, with `runs/trackc/frozen.json` holding the selected penalty and columns per target and feature set.
- **Two bugs fixed while fitting on discovery data.** A set missing a feature family was being fitted anyway (F9 without Theta). PCA projections are now zero-padded to exactly 16 dimensions.
- **Discovery cross-validation scores** are in `frozen.json`. They pool conditions, so they are exploratory and not the confirmatory metric.
- **Embedding cost.** Discovery embeddings took about 2 CPU s per encoding (738 CPU s for 185 checkpoints × 2 encoders).

## 3. Track B: does Theta encode learning progress?

**Hypothesis.** Theta's pretrained weight representations contain information about future generalization that simple statistics and known progress measures do not.

**Novelty boundary.** [Accuracy prediction from weights](https://arxiv.org/abs/2002.11448) and [hyper-representations](https://arxiv.org/abs/2110.15288) already predict network properties from weights. Theta was trained for weight reconstruction, so this tests a different use of an existing representation.

**Only the released Theta is used.** Iteration 1's Theta-like controller (`atlas/stage7/theta.py`) and any other home-made weight encoder are excluded as the object of study. This reverses the roadmap's decision to postpone the real Theta checkpoint: B tests an existing representation instead of spending compute on a weaker approximation of our own.

| Component | Pinned choice |
| --- | --- |
| Model | [`weightspacelabs/theta-200M`](https://huggingface.co/weightspacelabs/theta-200M), revision `1ca50ef01360affdefa2f704371f9d51ba7291d8`, MIT license; weights frozen and never fine-tuned |
| Package | `wsl-theta` 1.0.3.dev2 (`runs/emergence/theta-env`), unmodified `WeightSpacePipeline.encode` |
| Checkpoint embedding | The released convention from `weightspacelabs/theta-embeddings`: the encoder's posterior mean, averaged over all **valid** (unpadded) weight tokens, giving 128 dimensions |
| LAPE conditioning | Theta's own `LAYER_PROMPT` and `layer_string(key, shape)`, embedded by Qwen3-Embedding-8B (the producer in Theta's `lape_config.json`), first 512 dimensions, normalized by the pipeline. Vectors are computed once per string and committed under `configs/theta_lape/` |
| LAPE producer | Hosted inference now requires prepaid credits, so we run the official `Qwen/Qwen3-Embedding-8B-GGUF` Q8_0 build locally with llama.cpp. It is **accepted only if** it reproduces vectors already in Theta's 1.59M-entry LAPE store: mean cosine ≥ 0.999 and minimum ≥ 0.995 on 200 randomly sampled store strings. Otherwise B pauses at the gate. **Result (2026-12-11): passed**, mean cosine 0.99976, minimum 0.99831 (`configs/theta_lape/validation.json`). Implementation: `atlas/thetabridge/lape.py` |
| Bigger checkpoints | Theta-1B and Theta-3B are out of scope unless 200M passes and CPU cost permits |

**Calibration so far (2026-12-11).** Theta-200M (216M parameters) loads and encodes on CPU. A Stage 9 reasoner occupies one 2,048-token window (189 valid tokens at width 16, 509 at width 48). Encoding took about 5.6 s per checkpoint with 4 threads, measured while other jobs were running and with placeholder LAPE vectors (timing only). At that rate 1,000 checkpoints cost about 6 core-hours, the whole cap. The B addendum must therefore re-measure on an idle machine and reduce cost without touching Theta's weights or computation (for example, fewer checkpoints per run), or lower the checkpoint count before freezing.

With real LAPE vectors, a Stage 9 reasoner encodes to a finite 128-d embedding. Two different random initializations of the same architecture embed with cosine similarity 0.989, so a shared component dominates the mean-pooled latent. The prediction head must use standardized or centered features, and the PCA and norm baselines get the same preprocessing.

**Feasibility gate (before any confirmatory run).** B proceeds only if (1) the LAPE producer passes the check above, (2) Theta encodes every Track C architecture, and (3) the calibrated encoding cost fits within the cap. If any condition fails, B is reported as **infeasible**, not negative.

| Requirement | Preregistered proposal |
| --- | --- |
| Checkpoints | Those generated by Track C, at most 1,000 initially |
| Target | Whether a checkpoint generalizes within a fixed future training budget |
| Model | Frozen released Theta-200M embedding plus a lightweight head (logistic regression or a small MLP, chosen on validation runs) |
| Baselines | Weight norm, step, Fourier sparsity, mechanistic features, PCA of raw weights; also all non-Theta features combined. **Control (not a substitute for Theta):** the same Theta architecture with randomly initialized weights, run through the identical pipeline, to separate what Theta *learned* from what its tokenization and architecture give for free |
| Primary metric | Held-out AUROC; every split grouped by training run |
| Success | ≥ 0.05 absolute AUROC over the strongest single or combined baseline |
| Shortcut tests | Norm-normalized weights; standardized architecture metadata as a competing input |
| Compute cap | 6 CPU core-hours |

## 4. Track A: transferable inductive biases (runs in parallel)

**Hypothesis.** Brief alignment with a structurally appropriate *untrained* guide improves a transformer's later mathematical generalization more than alignment with an equally sized but inappropriate guide.

**Novelty boundary.** [Training the Untrainable](https://arxiv.org/abs/2410.20035) already transfers architectural priors through untrained guidance, including on sequence reasoning. Replicating it is not a result. The question is **which biases transfer, under what conditions, and whether they persist after the guide is removed**.

**Method.** Start from the published guidance method. For a frozen guide, align with 𝓛_align = 1 − CKA(H_T, H_G), then discard the guide and train the target normally.

| Reasoning task | Appropriate guide | Control guide |
| --- | --- | --- |
| Graph deduction | GNN | MLP |
| Iterative closure | Recurrent network | Feedforward network |
| Symmetry recognition | Equivariant network | Ordinary CNN |
| **Affine algebra-proof (added 2026-12-11)** | **Untrained wider network (width 48) guiding a width-16 target** | **Untrained network of the target's width** |

The wide-to-narrow row tests directly whether a wider network's *untrained* inductive bias helps a narrow network escape the chance plateau, without paying for full wide-model training. The metrics are plateau-escape probability and updates to Transition A, alongside total FLOPs to the gate, including the guide's forward passes.

| Requirement | Preregistered proposal |
| --- | --- |
| Primary metric | Total FLOPs to sustained 95% out-of-distribution accuracy, **including the alignment phase** |
| Baselines | Unguided target; inappropriate guide; the same extra compute spent on conventional training; the bias imposed directly by architecture |
| Success | ≥ 25% total compute reduction in at least two of the three task families, replicated across three seeds |
| Persistence check | Whether the advantage survives continued training after the guide is removed |
| Compute cap | 12 CPU core-hours |

## 5. Track D: causal acceleration (conditional)

Authorized **only if** B or C meets its success criterion.

**Hypothesis.** Intervening along a weight-space direction associated with future generalization reduces the total compute needed to acquire the capability.

| Requirement | Preregistered proposal |
| --- | --- |
| Controls | Random equal-norm updates; weight rescaling; the same compute as extra optimizer steps; tuned conventional optimization |
| Success | ≥ 25% total compute reduction (including the cost of finding the direction) without lower final generalization |
| Compute cap | 8 CPU core-hours |

## 6. Order and budget

| Order | Work | Cap (CPU core-hours) |
| --- | --- | ---: |
| 0 | Housekeeping and preregistration | — |
| 1 | Extended Stage 9 diagnostic | 6 |
| 2 | Track C | 12 |
| 3 | Track B (after its feasibility gate) | 6 |
| Parallel | Track A | 12 |
| Conditional | Track D | 8 |
| | **Ceiling** | **44** |

These are research allocations and thresholds chosen by us, not literature standards. Each track stops independently when it meets its stop rule or cap. No GPU spending is authorized in this iteration.

## 7. What counts as a result

| Result | Scientific value | Economic value |
| --- | --- | --- |
| Theta predicts accuracy only via weight norm | Low | Low |
| Theta forecasts acquisition in unfamiliar tasks beyond existing metrics | High | Potentially high |
| Guidance improves a familiar benchmark | Modest | Modest |
| Architectural priors systematically change how reasoning develops | High | High |
| Weight-space interventions reliably accelerate generalization | Very high | Very high |
