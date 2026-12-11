# Stage 5 mathematical capability transfer

The 2,507-parameter specialist solved every held-out deep equation across three seeds and all three test domains. The 10,209-parameter host began near chance. Frozen implantation transferred that ability in every run. Extended distillation internalized it in two of three identity-coded F7 hosts while retaining the measured host tasks. The NoT variants and the weight-only controller did not establish a cheaper, reliable path to the same outcome. [Revised Stage 5 plan](STAGE_5_PLAN.md)

## Algebra benchmark

The specialist learns the inverse steps of modular affine equations over prime fields. The larger transformer's source curriculum contains forward and residual evaluation. The evaluator tests two- and five-stage nested equations, six-stage equations alternating translations and scales, and solve-and-substitute problems that need a newly acquired inverse capability followed by the host's existing forward capability.

The common evaluator supplies the expression schedule, including reversing the order for solving and decomposing each affine stage into a shift and a scale. Each network learns the numerical transition associated with a step. It is supervised on individual moves, and the nested test expressions are generated independently. The benchmark concerns execution and transfer on parsed, scheduled expressions in these prime fields.

The transfer trials use identity-coded F7, a held-out F7 symbol code, and F11. The integration controller trained on F5 and F7 codebooks. The specialist and host for each trial were independently trained for that domain. Metrics use 256 new expressions per split and shared test cases across conditions. The held-out F7 code and F11 results test the controller's generalization to new weights and semantics.

## Main transfer matrix

The native internalization gate is at least 95% on five-stage equations with no more than a five percentage point drop from the source host on either retained task. Frozen implantation is an external reference. The table shows the final main-budget results. Costs are estimated mean GFLOPs, with all fields and seeds weighted equally. The additional total includes the specialist and controller work where used, over and above the original host training. The full ledger also includes that host training.

| Method | Deep F7 | Deep F7 new code | Deep F11 | Solve and substitute | Retain forward | Retain residual | Integration / additional total GFLOPs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Host before transfer | 13.80% | 13.80% | 10.03% | 12.46% | 50.56% | 59.77% | 0 / 0 |
| Specialist alone | 100% | 100% | 100% | — | — | — | 0 / 0.77 |
| A. Conventional fine-tuning | 64.06% | 60.81% | 67.58% | 54.60% | 64.89% | 72.18% | 21.24 / 21.24 |
| B. Distillation | 68.10% | 71.88% | 78.12% | 64.93% | 73.22% | 81.03% | 21.58 / 22.35 |
| C. Frozen implantation | 100% | 100% | 100% | 60.03% | 50.56% | 59.77% | 0 / 0.77 |
| D. Two-block NoT conversion | 62.37% | 89.32% | 62.76% | 13.06% | 13.37% | 12.24% | 14.59 / 15.36 |
| E. Add the converted task delta to the host | 14.19% | 13.80% | 10.42% | 13.50% | 12.89% | 12.80% | 14.59 / 15.36 |
| F. Weight-only integration | 14.58% | 13.93% | 9.90% | 11.59% | 50.56% | 59.77% | 0.003 / 367.87 |
| G. Weight-only integration and 30 updates | 25.26% | 22.66% | 9.64% | 15.06% | 15.84% | 21.79% | 0.89 / 368.75 |

A trains on exact inverse-step labels. B uses the specialist's softened predictions on the same inputs. A, B, and G also rehearse the host's earlier tasks on the same schedule. C executes the frozen specialist for inverse moves and the host for forward moves. D starts a fresh transformer and progressively replaces the specialist's retrieval and readout with native target layers. Its retained-task heads receive no rehearsal. E adds the difference between D's converted weights and the common initialization to the pretrained host. F writes a predicted delta into the host's native inverse readout. G starts from that same native update and uses brief exact-label tuning. The conversion schedule and controller are local NoT-inspired and Theta-like implementations.

At least one main-budget checkpoint crossed the deep-solve threshold in one of nine trials for A, two for B, and two for D before checking retention. Neither E nor G crossed it in any trial. Frozen implantation stayed at 100% on the alternating rule and deep solving splits. Its solve-and-substitute accuracy was limited by the forward host. The specialist by itself exposes only an inverse executor, so its score on that task is omitted.

## Weight-space integration diagnostic

The hypernetwork trained on 192 pairs from 12 source codebooks over F5 and F7, with early and final states from two host and two specialist training seeds per codebook. These are checkpoint pairs with shared training histories. The target is a ridge-fitted update to the receiver's inverse readout, obtained by querying the donor during corpus creation. At deployment, the controller derives the update directly from deterministic sketches of the two native parameter vectors and the prime. It writes the update into the host, which then runs on its own. The controller's learned weights and source codebook data were fixed before the three test domains.

Only 20 of 192 regression targets reached 95% atomic solve accuracy in the corpus. On held-out deep problems a direct, queried-donor ridge fit reached 17.45%, 20.18%, and 9.90% across the three domains. This limits what a controller trained to predict that readout update could achieve. The wrong-symbol donor control conjugates the specialist by an incompatible digit permutation while preserving its capability in that other code. It reached 14.19%, 14.19%, and 10.16%. A separate controller trained without donor weights reached 14.06%, 13.54%, and 8.98%. The matched donor delivered no consistent advantage. An inexpensive readout write therefore did not yield an inexpensive acquisition. Charging the corpus and controller work at first deployment makes the additional cost about 367.87 GFLOPs before the original host's training.

## Host-anchored NoT and internalization

The follow-up held the identity-coded F7 data and 1,500-update budget fixed across fine-tuning, distillation, and host-anchored NoT. The NoT variant aligns the frozen guide's clean intermediate state to the existing host, then withdraws it progressively while rehearsing the two host tasks. At inference it reloads as a single transformer. Both conventional controls use the same learning-rate schedule and retention data.

| Method | Deep solve | Solve and substitute | Retain forward | Retain residual | Trials passing solve and retention gate |
| --- | ---: | ---: | ---: | ---: | ---: |
| Extended fine-tuning | 79.30% | 73.31% | 80.73% | 87.24% | 1/3 |
| Extended distillation | 93.88% | 92.58% | 95.83% | 95.96% | 2/3 |
| Host-anchored NoT | 74.35% | 68.88% | 77.86% | 82.68% | 1/3 |

For the seed where all three methods passed, fine-tuning first reached the gate at 3.54 GFLOPs, distillation at 3.60, and host-anchored NoT at 7.25 of marginal work. The distillation and NoT numbers exclude 0.77 GFLOPs to train the specialist. The second distillation seed reached the gate after 29.97 GFLOPs, and its fine-tuning run did not cross the threshold in the tested budget. These runs demonstrate internalization in some hosts by distillation, without establishing a reproducible compute saving.

In the two successful extended-distillation seeds, the reloaded host scored 100% on deep equations. Keeping only the learned inverse readout while restoring the original shared body dropped accuracy to 14.45% and 15.23%. Keeping the adapted body and restoring the original inverse readout dropped it to 12.50% and 13.67%. Both parameter changes mattered. The internalization audit loaded no specialist during any of these evaluations.

## Reproduce on CPU

```sh
.venv/bin/python -m atlas.stage5.train
.venv/bin/python -m atlas.stage5.controller
.venv/bin/python -m atlas.stage5.experiment
.venv/bin/python -m atlas.stage5.anchored
.venv/bin/python -m atlas.stage5.audit
.venv/bin/python -m pytest -q
```

Checkpoints and Parquet ledgers live under `runs/stage5/`. FLOP estimates include the major dense and attention operations, source training, corpus construction, and controller training where relevant. Evaluation reuses atomic predictions across expressions. The inference column records the estimated work without that evaluation cache. Elementwise operations and optimizer overhead are outside the FLOP estimate. These are small-network results and leave foundation-scale internalization untested.
