# Stage 8 multi-scale reasoning training

On F7, periodic consolidation and cross-scale consistency both reached the joint generalization-and-retention gate at every ratio in all three seeds. At 1:8, median total compute to the gate was **183.60 GFLOPs for full fine-tuning, 93.99 for periodic consolidation, and 89.71 with consistency**. Training at a fixed narrow width reached the same gate at **80.46 GFLOPs** and was the cheapest condition. On the exploratory F11 replication, logic chains kept every condition below the joint gate. [Stage 8 plan](STAGE_8_PLAN.md)

## Experimental design

The full model starts from the Stage 6 host after 360 native-task updates and adds one residual feed-forward block. The block shares the host's representation and has 2,304 intermediate units at full width. Its output weights start at zero, so all conditions inherit the same starting function. The smaller training views execute the same backbone and a contiguous prefix of the intermediate units. The matched parameter count includes the common backbone and readouts.

| Nominal small-to-full ratio | Active parameters | Share of full parameters |
| --- | ---: | ---: |
| 1:2 | 85,177 | 50.01% |
| 1:4 | 42,602 | 25.01% |
| 1:8 | 21,282 | 12.49% |
| Full | 170,327 | 100.00% |

| Condition | Training schedule | Full-model updates out of 1,440 |
| --- | --- | ---: |
| A. Full fine-tuning | Use the full model on every batch. | 1,440 |
| B. Function-preserving growth | Start with a physically smaller model. Add the remaining units with zero outputs after update 1,080 and keep the existing optimizer state. | 360 |
| C. Fixed nested width | Train the small prefix throughout. Export it in the full dense layout. | 0 |
| D. Periodic consolidation | Train the prefix on seven updates, then train the full model on the eighth. | 180 |
| E. Cross-scale consistency | Use D's schedule and match the full representation to the detached small representation at the consolidation steps. | 180 |

Each seed receives the same ordered, labeled stream across conditions. Algebra, logic, and quadratic acquisition each get 480 updates. Every batch contains 48 current-task examples and 48 replay examples, with replay shared among native and earlier acquired tasks. Test inputs use the existing expressions and longer chains with their operation schedules supplied. The joint gate requires at least 95% on deep algebra, alternating algebra, solve-and-substitute, logic chains, and quadratic chains, and a loss of at most five percentage points on either original host task. The gate must hold on both an independently generated validation set and the existing test set at the same checkpoint. Each set has 256 examples per split.

The optimizer leaves skipped parameter chunks and their moments untouched. Checkpoints export one dense host with one merged residual block. Across the growth interventions, the largest logit change at expansion was **1.91 × 10⁻⁶**. The reloaded exports reproduced the training-model logits on the atomic evaluation grid.

## F7 primary comparison

All 39 trials passed the joint gate. The full baseline is run once per seed and paired against each width and method. The totals include 26.84 GFLOPs of common scaffold and host training per trial, plus all acquisition work through the first measured joint pass. The consistency arm also pays for its extra narrow forward passes. A failed run would be charged the matching full-model budget in the capped comparison.

| Method | Ratio | Joint passes | Median total GFLOPs to gate | Final logic accuracy |
| --- | --- | ---: | ---: | ---: |
| A. Full fine-tuning | Full | 3/3 | 183.60 | 100.00% |
| B. Grow | 1:2 | 3/3 | 131.45 | 98.44% |
| B. Grow | 1:4 | 3/3 | 110.43 | 99.87% |
| B. Grow | 1:8 | 3/3 | 92.31 | 99.48% |
| C. Fixed nested | 1:2 | 3/3 | 126.85 | 98.83% |
| C. Fixed nested | 1:4 | 3/3 | 95.94 | 99.35% |
| C. Fixed nested | 1:8 | 3/3 | 80.46 | 98.96% |
| D. Consolidate | 1:2 | 3/3 | 137.94 | 98.05% |
| D. Consolidate | 1:4 | 3/3 | 102.49 | 99.61% |
| D. Consolidate | 1:8 | 3/3 | 93.99 | 98.44% |
| E. Consistency | 1:2 | 3/3 | 135.23 | 99.22% |
| E. Consistency | 1:4 | 3/3 | 110.40 | 98.57% |
| E. Consistency | 1:8 | 3/3 | 89.71 | 99.74% |

Final F7 test accuracy was 100% on the other four capability splits and both retention splits throughout the matrix. At 1:8, consolidation and consistency reduced median total cost versus full fine-tuning by **48.8%** and **51.1%**. Fixed narrow training reduced it by **56.2%**. Every seed showed the same ordering between fixed narrow training and either consolidation arm on cost to the joint gate.

At 1:8, zeroing the trained tail of D and E after loading their first passing checkpoints preserved the joint gate in all six trials. The corresponding ablation of the always-full baseline failed in all three trials. This shows that the always-full model used its extra width, and that narrow training gave the other models a solution that fit inside the prefix. The cheaper fixed-width control makes the added capacity during consolidation unnecessary for the measured F7 gate. The retention result includes rehearsal on earlier labeled tasks.

## F11 sensitivity check

The 1:8 comparison was repeated on the existing F11 workload after observing the F7 pattern. Each run starts from its own Stage 6 F11 host, so this probes a harder workload at the same budget. Both the training and evaluation use F11 arithmetic.

| Method | Joint passes | Final logic accuracy | Total GFLOPs spent |
| --- | ---: | ---: | ---: |
| A. Full fine-tuning | 0/3 | 93.62% | 208.89 |
| B. Grow | 0/3 | 87.11% | 117.60 |
| C. Fixed nested | 0/3 | 89.45% | 87.17 |
| D. Consolidate | 0/3 | 86.85% | 102.38 |
| E. Consistency | 0/3 | 91.28% | 104.88 |

All methods reached 100% on the other final test splits, including both native tasks. On the complete F11 atomic logic grid, full fine-tuning and consistency scored 96.67% and 96.17% respectively. Their longer-chain scores fell to 93.62% and 91.28%. No checkpoint crossed the joint gate on both splits, so every F11 run has a censored cost to matched accuracy. The figures in the table are costs spent at the fixed budget. Consistency had the best mean logic score among the narrow schedules, below the full baseline and below the gate.

## Research decision

The authorized consolidation conditions pass the F7 test. The broader acquisition result is specific to workloads that fit the small active network. Fixed nested training is both the strongest compute baseline and the simplest explanation for the savings here. Periodic full-model work produced no cost-to-gate advantage over that control. The F11 result leaves open whether a workload requiring the extra width would benefit from consolidation. This is evidence for reducing training compute by executing a smaller view of one model on this benchmark. Evidence that a larger model needs its extra capacity and can acquire a capability using mostly the smaller view is still missing.

LiGO learns a linear model-growth operator. Evolving Subnetwork Training and RAPTR vary active subnetworks through training. Transformer stacking studies depth growth. Stage 8 instead varies the active width of one residual feed-forward block on a common pretrained host and evaluates sequential mathematical acquisition. [LiGO](https://arxiv.org/abs/2303.00980), [Evolving Subnetwork Training](https://proceedings.mlr.press/v235/li24k.html), [Progressive Subnetworks](https://arxiv.org/abs/2402.05913), [Stacking Your Transformers](https://arxiv.org/abs/2405.15319)

## Reproduce on CPU

These commands use the Stage 6 host checkpoints and ledger under `runs/stage6/`.

```sh
.venv/bin/python -m atlas.stage8.train
.venv/bin/python -m atlas.stage8.summarize
.venv/bin/python -m atlas.stage8.audit
.venv/bin/python -m atlas.stage8.train --domain F11-heldout-field --ratios 8 --output runs/stage8/f11
.venv/bin/python -m atlas.stage8.summarize --ratios 8 --output runs/stage8/f11
.venv/bin/python -m atlas.stage8.audit --domain F11-heldout-field --output runs/stage8/f11
.venv/bin/python -m pytest -q
```

Checkpoints, validation and test traces, paired costs, and ablation results are in `runs/stage8/`. The FLOP estimate counts matrix operations at the executed widths. The shared transformer runs at every width, so the small-to-full parameter ratio is different from the FLOP ratio. The estimator excludes evaluation, elementwise work, and optimizer bookkeeping. The logs also record CPU training time.
