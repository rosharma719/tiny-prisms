# Stage 3 demonstration-only reasoning

A frozen library of five learned specialists reached **99.22%** on held-out two-operation compositions and **97.92%** on three-operation rules. The shared transformer with the same feature views reached **95.31%** and **84.64%** with its pretrained weights frozen. The exact symbolic interpreter reached **98.44%** and **96.88%**. The learned library’s four-operation performance was below the oracle-routed library’s, and it did not acquire the genuinely new operation from demonstrations. [Experiment plan](STAGE_3_PLAN.md)

## What the models saw

Each episode has four independently generated demonstration scenes with start and end entities, plus a fresh query scene and start entity. The controller receives the cards and the demonstrated end entities. The generating rule, intermediate entities, and query answer are withheld from its forward pass. During downstream training, the query answer provides the loss. Only the oracle gets the true rule at evaluation.

The five specialist slots predict transitions among nine entities. Binding reads a key-to-value association. Correspondence matches permuted bit descriptors. Comparison chooses an entity based on the relation between two numeric scores. Constraint filtering finds the assignment consistent with an observed variable and a modular-sum restriction. Transformation applies a rotation or reflection on a 3×3 grid using the spatial operation shared with the procedural grid grammar. Binding was retrained on the common card format for this experiment. The Stage 2 checkpoint and results were preserved.

The controller enumerates candidate sequences of learned transitions and weights them by their likelihood on the demonstrations. It trains on rules of at most two operations. All models search the same grammar up to four operations at evaluation. The shared dense transformer uses the same router. The field-matched dense transformer also uses the same views of the cards as the specialists, while sharing one encoder and scorer across operations. These controls keep latent program search and access to the card data common across conditions. They also delimit the result to inducing a rule within a supplied library and search grammar.

## Primitive pretraining and held-out tasks

Each pretraining architecture saw the same 21,600 scenes per seed and the same exact primitive supervision. The five modular networks have independent parameters and losses. Across three seeds, each reached at least 97.7% on its primitive. Comparison was the hardest primitive for the field-matched dense control at this budget (79.6–91.0%), and the unmasked dense transformer also struggled with the constraint primitive.

Entries are percentage accuracy over 128 fresh episodes per split, averaged across three training seeds where applicable. Learned conditions show the result after 125 updates. The oracle and symbolic baselines do not use these updates.

| Condition | Familiar-rule induction | Held-out pairs | Three operations | Constructible four-operation rule | New primitive |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dense transformer from scratch | 11.98 | 13.28 | 11.72 | 12.50 | 13.02 |
| Dense transformer, primitive pretrained | 51.82 | 42.97 | 30.47 | 14.58 | 11.20 |
| Field-matched shared transformer, adaptable | 95.31 | 93.49 | 84.11 | 56.25 | 12.50 |
| Field-matched shared transformer, frozen | 94.27 | 95.31 | 84.64 | 60.94 | 11.20 |
| Random frozen specialists | 13.80 | 11.72 | 11.20 | 8.59 | 9.64 |
| Jointly trained modular model | 11.46 | 10.42 | 10.16 | 13.80 | 12.76 |
| Frozen pretrained specialists | 99.22 | 99.22 | 97.92 | 83.85 | 10.94 |
| Adaptable pretrained specialists | 98.44 | 98.18 | 94.53 | 80.47 | 11.72 |
| Oracle-routed pretrained specialists | 99.22 | 100.00 | 100.00 | 98.44 | 0.00 |
| Symbolic interpreter | 100.00 | 98.44 | 96.88 | 85.16 | 0.00 |
| Symbolic interpreter with the new primitive | 100.00 | 98.44 | 96.88 | 85.16 | 100.00 |

The constructible task embeds a held-out two-operation macro inside a four-operation rule. The genuinely new operation is a cyclic column shift. Every new-operation episode is checked so that no sequence from the existing depth-four grammar explains its demonstrations. The symbolic baseline chooses the shortest consistent rule and votes among ties. It abstained on the entire new-operation split. Allowing the new rule in the symbolic grammar solved those episodes. The neural models stayed near the nine-way chance level on this split.

The modular bank used an estimated 2.32 million matrix-multiply FLOPs per full search episode. The unmasked and field-matched dense banks used 2.29 million and 2.48 million. These counts include the common router, but omit elementwise operations, evaluation, and optimizer work from training cost. The exact interpreter operates on integer transitions and is reported separately. The 125-update scratch results characterize this training budget and routing setup.

## Routing and causal checks

The frozen library’s highest-probability sequence matched the generating rule in 98.70% of held-out pair episodes, 95.83% of three-operation episodes, and 79.69% of constructible episodes. Exact rule accuracy penalizes alternative rules even when they give the correct answer.

Each intervention changed one specialist’s transition matrix in the query scene and kept the demonstration states fixed. For counterfactual fidelity, the probe transplanted that matrix from another query scene and checked whether the model produced the new exact answer. This score conditions on a correct original prediction and a replacement that changes the exact answer. Ablation replaced the specialist’s query transitions with uniform probabilities. The unused control transplanted a specialist outside the generating rule.

| Specialist | Clean accuracy when used | Accuracy after ablation | Counterfactual fidelity | Answer preserved when unused |
| --- | ---: | ---: | ---: | ---: |
| Binding | 98.90% | 20.68% | 98.92% | 99.81% |
| Correspondence | 99.25% | 30.47% | 99.53% | 100.00% |
| Comparison | 97.76% | 12.80% | 97.87% | 100.00% |
| Constraint filtering | 99.25% | 11.59% | 99.79% | 99.90% |
| Transformation | 100.00% | 11.39% | 100.00% | 100.00% |

These are pooled results over three seeds on held-out pairs. They establish causal use of the five specialists within the same trained library. The experiment did not estimate the learning-cost benefit of implanting each specialist independently into a separate host.

## Cost across three downstream families

The same controller and bank ran through analogy, deduction, and spatial reasoning in that order. Trainable models continued updating the same weights. The run stopped on each family when a 192-episode validation split reached 90%, or after 120 updates, and measured performance on a separate 192-episode test split. The source cost was paid once per model. The table counts threshold passes that held on both validation and test across nine seed–family combinations.

| Condition | Analogy test | Deduction test | Spatial test | Threshold passes |
| --- | ---: | ---: | ---: | ---: |
| Continual dense from scratch | 11.11% | 9.72% | 11.28% | 0/9 |
| Continual dense, primitive pretrained | 92.88% | 13.72% | 10.59% | 2/9 |
| Continual field-matched transformer, adaptable | 100.00% | 78.47% | 36.63% | 4/9 |
| Continual field-matched transformer, frozen bank | 100.00% | 85.07% | 99.48% | 6/9 |
| Frozen specialists | 100.00% | 97.05% | 99.83% | 9/9 |

The specialist library cleared every threshold before any downstream updates. Its 21.94 billion estimated source FLOPs amortized to 21.94, 10.97, and 7.31 billion per family after one, two, and three families. The records track costs spent on uncompleted families separately from threshold crossings. This measures reuse of the same library on a finite battery, with inference work accounted for separately. It does not measure consolidation of new abstractions back into the library.

### Pretraining compute to the same threshold

A separate audit took snapshots every 50 primitive-training updates and ran each frozen bank with the same untrained router on independent 192-episode splits. It looked for the first snapshot that crossed 90% on all three families and separately recorded the first crossing for held-out pairs. The shared field-matched transformer was allowed up to 900 updates for this comparison.

| Architecture | First step reaching 90% on held-out pairs, by seed | Mean source GFLOPs | First step reaching 90% on all three families, by seed | Mean source GFLOPs |
| --- | --- | ---: | --- | ---: |
| Specialist library | 100, 100, 100 | 4.88 | 150, 150, 150 | 7.31 |
| Field-matched shared transformer | 250, 350, 300 | 16.00 | 450, 650, 550 | 29.34 |
| Unmasked dense transformer | Unmet by 450 | — | Unmet by 450 | — |

The library used about one quarter of the estimated pretraining compute of the field-matched shared transformer to reach the common three-family threshold. The field-matched model improved with longer pretraining. Its mean deduction accuracy reached 95.83% at 900 steps. The source sweep isolates cost before downstream fitting. The sequential experiment above measures the separate effect of continuing to train on each task.

## Reproduce on CPU

```sh
.venv/bin/python -m atlas.stage3.pretrain
.venv/bin/python -m atlas.stage3.experiment
.venv/bin/python -m atlas.stage3.economics
.venv/bin/python -m atlas.stage3.pretrain --archive --steps 450 --kinds modular dense --output runs/stage3/source_curve
.venv/bin/python -m atlas.stage3.pretrain --archive --steps 900 --kinds field_matched --output runs/stage3/field_extended
.venv/bin/python -m atlas.stage3.source_curve
.venv/bin/python -m atlas.stage3.source_curve --output runs/stage3/field_extended
.venv/bin/python -m pytest -q
```

Model checkpoints and Parquet results are under `runs/stage3/`, including `primitives.parquet`, `induction.parquet`, `routes.parquet`, `causal.parquet`, `economics.parquet`, and `retention.parquet`. The audit curves are in `source_curve/downstream_curve.parquet` and `field_extended/downstream_curve.parquet`. All runs used the CPU.
