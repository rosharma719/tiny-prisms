# Stage 6 transfer-compatible pretraining

Starting from the same pretrained scaffold made direct transfer of algebra possible in two held-out F7 trials after 120 independent host updates. At 360 updates, replacing the shared prefix recovered both transfers. In one seed, transfer reached the solve-and-retention gate with **3.10 estimated GFLOPs** versus **5.72** for matched fine-tuning. The other seed was cheaper to fine-tune. Each transferred host runs as a single native transformer checkpoint. [Stage 6 plan](STAGE_6_PLAN.md)

## Scaffold and success criteria

Each experiment starts from its Stage 5 pretrained algebra host. The scaffold initializes the inverse mode and readout from residual evaluation, which already contains the inverse-translation case. It receives no inverse labels at this step. A 10,999-parameter, one-block donor specializes on inverse arithmetic with forward and residual rehearsal. The 20,567-parameter recipient starts with the same native prefix plus a residual second block whose output starts at zero. Independent host training updates both the existing prefix and the second block on forward and residual evaluation. It receives no inverse examples before transfer.

The transfer intervention adds the donor's actual change from its scaffold to the matching native host weights. At divergence zero, the zero-output second block makes the expanded model reproduce the donor after the write. That is a construction check. Positive results after independent host training provide the more informative test. The independent-ancestry control takes a different seed's donor and subtracts its own origin before adding the resulting delta to the same recipient. It uses the same field and symbol code.

The gate is 95% accuracy on Stage 5 five-stage equations, with losses of at most 5 percentage points on each retained task relative to the same recipient immediately before transfer. Results use 192 held-out expressions per split. All methods use the same Stage 5 affine execution schedule. The three evaluation domains are identity-coded F7, unseen-coded F7, and F11. The initial solves are near chance. Only two of nine final nested donors reach 95% on deep equations, so the transfer results are reported over all nine as well as for the gate-crossing donors. This distinguishes failure to train a capable nested donor from failure to integrate one.

## 6A–6C. Ancestry, nesting, and divergence

Scores below average the nine seed–domain combinations. Transfer rows use the final donor checkpoint. Gate passes count a seed–domain pair if a readout from the recorded donor checkpoints passes both tests.

| Transfer | Host updates | Deep solve | Forward retention | Residual retention | Gate passes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Same-size shared delta | 0 | 69.73% | 72.63% | 80.15% | 2/9 |
| Same-size independent delta | 0 | 13.37% | 33.16% | 37.91% | 0/9 |
| Nested shared delta | 0 | 69.73% | 72.63% | 80.15% | 2/9 |
| Nested shared delta | 120 | 47.16% | 49.94% | 60.36% | 2/9 |
| Nested shared delta | 360 | 47.22% | 54.28% | 59.55% | 0/9 |
| Nested independent delta | 120 | 13.19% | 49.48% | 52.20% | 0/9 |
| Nested independent delta | 360 | 13.25% | 56.54% | 59.49% | 0/9 |

Before transfer, the expanded host's forward and residual scores averaged 93.58% and 93.46% at 120 updates, and 96.35% on both tasks at 360. The plain delta frequently overwrote gains made by independent training. In F11, mean deep solve after a shared delta fell from 73.09% at divergence zero to 14.06% at divergence 360. No F11 donor met the deep-solve gate even before divergence. The two native 120-update transfers passed at donor updates 120 and 720, with 3.10 and 18.59 GFLOPs of marginal specialization and write work respectively. The full ledger counts the scaffold once and charges independent host evolution separately. Native checkpoint reloads verify the passing transfers against the original evaluation.

### Matched training cost and endpoint replacement

Checkpoint zero is useful for the nesting check. The compute comparison starts from the same pretrained recipient after independent training. Fine-tuning the expanded host and training the smaller donor use the same exact-label and rehearsal protocol. The compared checkpoint is the first measured solve-and-retention pass. In the cheaper identity-coded case after 120 host updates, the equal-compute fine-tuning checkpoint reached 98.44% solve accuracy but retained only 53.12% residual accuracy. It first passed both tests at the later checkpoint shown below.

| Recipient | Transfer route | Transfer / fine-tuning marginal GFLOPs | Transfer / fine-tuning total GFLOPs |
| --- | --- | ---: | ---: |
| F7 identity, seed 0, after 120 host updates | Add the observed donor delta | 3.10 / 5.72 | 21.22 / 23.84 |
| F7 held-out code, seed 1, after 120 updates | Add the observed donor delta | 18.59 / 4.08 | 36.71 / 22.21 |
| F7 identity, seed 0, after 360 updates | Replace the shared prefix with the donor endpoint | 3.10 / 5.72 | 29.93 / 32.55 |
| F7 held-out code, seed 1, after 360 updates | Replace the shared prefix with the donor endpoint | 9.29 / 4.08 | 36.13 / 30.92 |

Endpoint replacement is a diagnostic assembled after seeing the divergence results. It copies the trained donor's matching tensors into the larger host and leaves the independently trained second block in place. At the final donor checkpoint it averaged 82.41% deep solve after 120 host updates and 77.49% after 360, with two of nine gate passes at each point. This gives a simpler baseline for the learned controller. It also gives a trade-off specific to the tested retention tasks, because the write overwrites the shared prefix. Reloaded passing checkpoints also passed on Stage 5's original 256-expression test sets. For example, the successful identity-coded endpoint transfer after 360 updates scored 99.61% on deep solving, 100% on forward retention, and 98.83% on residual retention in that audit.

## 6D. Recovering compatibility

Starting from the direct delta in the identity-coded F7 host after 360 updates, the recovery comparison gives both methods 360 updates and the same teacher and rehearsal batches. The NoT-inspired arm fits an activation bridge into the expanded recipient and progressively withdraws the donor representation. The distillation arm stays entirely on the native recipient path during training.

| Recovery method | Deep solve | Solve and substitute | Forward retention | Residual retention | Gate passes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Distillation | 69.44% | 70.66% | 100% | 100% | 1/3 |
| NoT realignment | 68.06% | 71.53% | 100% | 100% | 1/3 |

The same seed passed both gates. Distillation recovered it after 30 updates, at 25.04 GFLOPs including donor specialization. NoT recovered it after 120 updates, at 30.49 GFLOPs. The two failing runs had weaker learned donors. Both recovery methods restored earlier tasks, with limited evidence that progressive alignment itself improves efficiency.

## 6E. Input ablation for the learned delta predictor

The controller learns six gains for parameter blocks on 16 source host–donor pairs, covering four source codebooks, two seed ancestries, and two host checkpoints. The test codebooks and host checkpoints are excluded from this training. Endpoint weights use the difference between the trained donor and recipient's current prefix as the candidate direction. The task-delta variants use the change measured from the donor's own origin. Activation fingerprints use 48 unlabeled forward examples. Gradient features use 48 labeled examples. The donor-blind control uses the mean source-corpus direction. For the shuffled-donor control, the trained donor and its origin are recoded together in a different symbol basis, preserving the algebra capability while making the update incompatible with the recipient's code.

| Controller input | Deep solve at 0 updates | Deep solve at 120 updates | Deep solve at 360 updates | Gates at 0 / 120 / 360 |
| --- | ---: | ---: | ---: | ---: |
| Endpoint weights | 44.27% | 57.47% | 56.60% | 1 / 1 / 1 |
| Task delta | 51.74% | 45.02% | 44.27% | 2 / 0 / 0 |
| Delta and activations | 38.31% | 43.87% | 40.34% | 1 / 0 / 0 |
| Delta and gradients | 59.09% | 43.34% | 44.16% | 2 / 0 / 0 |
| Donor blind | 13.25% | 12.33% | 12.79% | 0 / 0 / 0 |
| Shuffled donor | 20.37% | 13.31% | 14.00% | 0 / 0 / 0 |

The matched task-delta controller uses information from the donor, but its learned scaling falls below the plain shared delta at every divergence point. The endpoint variant is a different update direction and works best after independent training. Its 56.60% average at 360 updates is below the 77.49% of simply replacing the prefix. Corpus and controller pretraining cost about 347.45 GFLOPs for the task-delta arm. The cost per application is tiny by comparison. At divergence 360, the end-to-end cold total averages 397.52 GFLOPs. This is evidence for donor dependence in a constrained setting, with no evidence of a general purpose low-cost operator.

## 6F. Sequential acquisitions

Three donors independently acquire affine solving, conditional rewrite chains, and quadratic modular update chains. The ordered logical task applies a value-guarded rewrite when the current fact matches its antecedent. The quadratic task repeatedly squares and shifts the current value. Both use the same symbol stream and are evaluated on longer independent chains. The controller in the sequential condition was fitted on algebra updates only.

| At 360 host updates | Deep solve | Rewrite chains | Quadratic chains | Retained forward |
| --- | ---: | ---: | ---: | ---: |
| Each capability added to a fresh copy of the same host | 62.85% | 62.85% | 85.07% | — |
| After all three direct deltas in one host | 14.41% | 23.78% | 20.31% | 17.01% |
| After all three controller-scaled deltas in one host | 12.33% | 26.04% | 23.09% | 15.28% |

The fresh-copy row takes each capability score from its own single-transfer trial. The sequential rows score all three capabilities in the same native checkpoint. Their forward retention fell from a pre-transfer 100% in these identity-coded trials. Both sequential treatments show substantial interference.

## Reproduce on CPU

```sh
.venv/bin/python -m atlas.stage6.train
.venv/bin/python -m atlas.stage6.experiment
.venv/bin/python -m atlas.stage6.controller
.venv/bin/python -m atlas.stage6.controls
.venv/bin/python -m atlas.stage6.controls --fine-divergence 360
.venv/bin/python -m atlas.stage6.sequence
.venv/bin/python -m pytest -q
```

The ledger and checkpoints are under `runs/stage6/`. FLOPs use the same dense and attention estimate as Stage 5, plus the cost of the expanded native block, labeled or unlabeled calibration, and controller training where applicable. The evaluation cache precomputes each native atomic transition for reuse across expressions. Model sizes and CPU results here are specific to this algebra benchmark.
