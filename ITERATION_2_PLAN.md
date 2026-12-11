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

## 2. Track C: predicting when reasoning is acquired

**Hypothesis.** Mechanistic measurements of an emerging circuit predict *when* generalization will occur better than ordinary optimization statistics do.

**Novelty boundary.** [Progress measures](https://arxiv.org/abs/2301.05217) already show that circuit formation precedes grokking in modular addition. The contribution here must be **forecasting time to acquisition, across tasks**, out of sample.

| Requirement | Preregistered proposal |
| --- | --- |
| Tasks | Modular addition (positive control), then affine equations, modular multiplication and other algorithmic tasks |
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

## 3. Track B: does Theta encode learning progress?

**Hypothesis.** Theta's pretrained weight representations contain information about future generalization that simple statistics and known progress measures do not.

**Novelty boundary.** [Accuracy prediction from weights](https://arxiv.org/abs/2002.11448) and [hyper-representations](https://arxiv.org/abs/2110.15288) already predict network properties from weights. Theta was trained for weight reconstruction, so this tests a different use of an existing representation.

**Feasibility gate (before any confirmatory run).** The `wsl_theta` package is installed in `runs/emergence/theta-env`, but no Theta-200M weights are on disk, and iteration 1 used only a Theta-like controller of its own. B proceeds only if (1) the weights can be obtained under a usable license, (2) Theta accepts the Track C architectures, and (3) embedding 1,000 checkpoints fits within the cap. If any condition fails, B is reported as **infeasible**, not negative. This reverses the roadmap's decision to postpone the real Theta checkpoint. The justification is that B tests an existing representation instead of spending compute on a weaker approximation of our own.

| Requirement | Preregistered proposal |
| --- | --- |
| Checkpoints | Those generated by Track C, at most 1,000 initially |
| Target | Whether a checkpoint generalizes within a fixed future training budget |
| Model | Frozen Theta-200M plus a lightweight head |
| Baselines | Weight norm, step, Fourier sparsity, mechanistic features, PCA of weights, and a randomly initialized encoder of the same architecture; also all non-Theta features combined |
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
