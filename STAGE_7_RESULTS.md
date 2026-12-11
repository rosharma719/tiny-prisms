# Stage 7 capability transport

After 360 independent host updates, matched fine-tuning passed the algebra solve-and-retention gate in **9 of 9** trials. Prefix replacement passed in **2 of 9**. The five new transport approaches produced **zero additional algebra passes**. Prefix replacement still saved compute in one paired trial, but its failure-inclusive median total was **75.85 GFLOPs**, compared with **31.74 GFLOPs** for fine-tuning. Freezing or anchoring the host interface during pretraining restored the same two transfers when using plain deltas. [Stage 7 plan](STAGE_7_PLAN.md)

## Matched setup

The main comparison uses the Stage 6 20,567-parameter hosts after 360 updates and their paired 10,999-parameter donors. It tests the same 192 held-out expressions in each of nine domain–seed combinations. The host must score at least 95% on five-stage modular equations and lose at most five percentage points on each earlier task, relative to its own state immediately before transfer. The two source-qualified pairs are identity-coded F7 seed 0 and held-out-code F7 seed 1. Only those two final donors reach 95% on deep equations themselves. The report shows both those cases and all nine so donor training failures are visible.

Transfer uses the recorded donor checkpoints at 120, 360, 720, and 900 specialization updates. The ordinary fine-tuning control uses the same training data and rehearsal as Stage 6. This stage adds the three F11 fine-tuning trials to complete the nine-way cohort. Every transported model is compiled as a single native host before evaluation. The test tasks and thresholds are common across methods.

## 7A–7E. Transport after divergence

The table reports mean percentages at the final donor checkpoint. Gate passes count pairs that clear the gate at any measured checkpoint. The relative and endpoint Jacobian objectives share one native update basis. Prefix repair is an exploratory variant added after the initial local solves, and starts its smaller trust region from the prefix replacement.

| Method | Deep solve | Solve and substitute | Forward retention | Residual retention | Gate passes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Plain donor delta | 47.22% | 42.30% | 54.28% | 59.55% | 0/9 |
| Prefix replacement | 77.49% | 69.73% | 76.62% | 81.08% | 2/9 |
| A. Weight permutation | 47.22% | 42.30% | 54.28% | 59.55% | 0/9 |
| B. Activation alignment | 47.05% | 41.78% | 54.28% | 59.55% | 0/9 |
| C. Empirical Fisher weighting | 15.22% | 18.11% | 80.61% | 81.37% | 0/9 |
| D. Jacobian transport of donor change | 13.31% | 16.03% | 96.53% | 96.47% | 0/9 |
| D. Jacobian fit to donor endpoint | 13.14% | 16.20% | 97.74% | 97.51% | 0/9 |
| D. Jacobian repair from the copied prefix | 39.58% | 43.00% | 83.68% | 83.62% | 0/9 |
| E. Nonlinear learned transport | 32.00% | 31.08% | 73.84% | 72.22% | 0/9 |
| E. Learned transport with shuffled donor | 10.65% | 10.82% | 13.77% | 12.15% | 0/9 |
| E. Donor-blind learned transport | 13.77% | 16.15% | 93.40% | 93.92% | 0/9 |

**Permutation sanity check.** A synthetic condition permutes the expanded host's feed-forward units and whole attention heads without changing its unadapted function. On these gauge-only recipients, a raw delta scores 14.58% deep solve and both weight and activation matching recover the donors' 69.79% mean. On the real 360-update recipients, weight matching returns the identity assignment in every case. Discrete gauge changes therefore explain the synthetic failure, while the observed divergence involves changes that these permutations do not correct.

**Activation and Fisher controls.** Activation alignment matches the feed-forward units and attention heads on unlabeled examples and aligns the active task readout delta using a residual-space orthogonal map. Fisher weighting estimates squared per-example gradients from 48 labeled retained-task examples and shrinks donor changes along sensitive coordinates. It protects some prior accuracy, at the cost of suppressing almost all algebra transfer in this implementation.

**Functional transport.** The solver uses central directional differences of the host's Jacobian in a twelve-direction basis. The basis uses the donor delta and the endpoint difference for each of six parameter groups. A ridge-regularized local solve fits centered logit changes on atomic inverse steps and penalizes changes on earlier tasks. The endpoint control separates a failed relative-change target from a failed local basis or optimization. The respective final-checkpoint mean calibration residual norms decreased from 4.25 to 3.31 and from 5.01 to 4.14. Those local improvements did not produce deep equation solving. Starting from the replaced prefix also lowered the calibration loss, while losing the two algebra passes from the unmodified prefix. The experiment bounds this chosen subspace and calibration objective.

**Learned transport.** The predictor emits coefficients for the same structured basis, conditioned on weight-drift summaries and 16 unlabeled atomic probes. Its training pairs use four source codebooks and two source recipient snapshots. It predicts an update directly from those inputs at application time. The matched donor provides useful information relative to the shuffled and blind controls. Its scores remain below simple prefix replacement. Its first-deployment ledger includes 338.59 GFLOPs for the source pairs and 8.56 GFLOPs for the predictor fit. The 16 pairs share source training histories.

## Paired compute, including failures

The common budget is the cost of the full 900-update conventional run plus the shared scaffold and native host training. Each method's cost-to-gate uses the first measured passing donor checkpoint and charges prior integration attempts. A failed attempt is charged the matched budget in the capped statistic. A second statistic charges work spent trying transfer, then the matched fine-tuning cost on a failure. For receptive policies, the fallback also charges the conventional host branch if it must be rebuilt from the scaffold. Cold costs charge the full learned controller or policy. The ledger separately spreads that upstream cost over nine applications.

| Method | Passes within the matched budget | Median capped total GFLOPs | Median total GFLOPs with fine-tuning fallback |
| --- | ---: | ---: | ---: |
| Matched fine-tuning | 9/9 | 31.74 | 31.74 |
| Plain delta | 0/9 | 75.85 | 54.97 |
| Prefix replacement | 2/9 | 75.85 | 54.15 |
| Local Jacobian, donor endpoint target | 0/9 | 75.85 | 58.25 |
| Nonlinear learned transport, cold | 0/9 | 75.85 | 402.14 |
| Nonlinear learned transport, upstream cost spread over nine hosts | 0/9 | 75.85 | 93.56 |

Prefix replacement still costs 29.93 versus 32.55 GFLOPs total in the successful identity-coded seed, and 36.13 versus 30.92 in the opposite direction in the other successful seed. The failure-inclusive comparison preserves those paired observations without treating them as the expected economics of the method.

## Held-out task families and sequential acquisition

The learned controller trained on algebra only. The held-out families use Stage 6's conditional-rewrite logic chains and modular quadratic chains. The final logic donor qualified in one of three seeds and the quadratic donor in two. Prefix replacement reached 88.02% on logic and 87.50% on quadratic chains, with joint acquisition and retention in zero and one seed, respectively. Prefix Jacobian repair passed in the same quadratic seed. The learned controller scored 35.94% and 43.23% and cleared neither gate.

The sequential test uses all three donors in one 360-update F7 host. At every step, the methods with retention objectives are calibrated on the earlier acquired modes as well as the two native tasks. The control that keeps the earlier readouts preserves those weights while replacing the shared prefix.

| Method after all three acquisitions | Algebra | Logic | Quadratic | Retained forward |
| --- | ---: | ---: | ---: | ---: |
| Plain deltas | 14.41% | 23.78% | 20.31% | 17.01% |
| Prefix replacement | 17.36% | 13.19% | 87.50% | 90.10% |
| Prefix replacement with earlier heads kept | 17.53% | 12.67% | 87.50% | 90.10% |
| Fisher weighting | 17.71% | 26.39% | 23.61% | 38.54% |
| Local Jacobian, donor endpoint target | 15.80% | 24.83% | 24.83% | 100.00% |
| Nonlinear learned transport | 15.28% | 27.26% | 32.99% | 63.19% |

No sequence met the joint gate. Prefix replacement preserved most of the most recent capability and lost the earlier ones. Keeping earlier readouts alone barely changed the result, which implicates changes to the representation they consume. Strict functional retention preserved the old forward task in these trials while acquiring little of the new functionality.

## Pretraining for receptivity

The held-out branches start from the same scaffold and receive the same 360-update native-task stream. The frozen-interface arm trains the expanded extension and native readouts while fixing the existing shared body. The anchor arm penalizes deviation from the scaffold's representations during native training. The learned arm meta-trains per-block learning-rate multipliers on source branch pairs. Each outer episode differentiates through four first-order AdamW steps and evaluates native performance, hypothetical donor acquisition, and post-transfer retention. At deployment the learned policy controls native-task training, using no solved examples from the held-out capability. The later transfer is plain addition for all four arms.

| Recipient policy | Native forward before transfer | Native residual before transfer | Deep solve after final donor | Gate passes at any donor checkpoint |
| --- | ---: | ---: | ---: | ---: |
| Conventional | 96.35% | 96.35% | 47.22% | 0/9 |
| Freeze shared body | 97.22% | 98.67% | 70.95% | 2/9 |
| Anchor native activations | 100.00% | 100.00% | 75.52% | 2/9 |
| Meta-learned plasticity | 100.00% | 99.25% | 49.83% | 0/9 |

The policy comparison requires maintaining the conventional host's native scores within five points both before and after transfer, so lowering the recipient's baseline cannot earn a pass. The frozen arm passed on both qualified donors with the final donor and at earlier checkpoints. The activation anchor passed on both at earlier checkpoints and on one with the final donor. The meta-learned policy reduced input, attention, encoder, and extension learning rates, but it did not recover a transfer. Simple compatibility constraints during pretraining are the clearest positive result of this stage. They have yet to make transfer reliable across these donors or establish a lower paired median cost.

## Reproduce on CPU

The commands assume the [Stage 6 checkpoints and ledgers](STAGE_6_RESULTS.md) under `runs/stage6/`.

```sh
.venv/bin/python -m atlas.stage7.experiment
.venv/bin/python -m atlas.stage7.theta
.venv/bin/python -m atlas.stage7.pretrain
.venv/bin/python -m atlas.stage7.controls
.venv/bin/python -m atlas.stage7.receptive_eval
.venv/bin/python -m atlas.stage7.sequence
.venv/bin/python -m atlas.stage7.costs
.venv/bin/python -m pytest -q
```

Native checkpoints and Parquet ledgers are under `runs/stage7/`. The ledger counts approximate forward and backward matrix operations, calibration, donor and host training, and upstream training where applicable. Elementwise operations, optimizer bookkeeping, and evaluation are outside the matrix FLOP estimate. This is a laptop-scale test on explicitly scheduled modular arithmetic and rule chains.
