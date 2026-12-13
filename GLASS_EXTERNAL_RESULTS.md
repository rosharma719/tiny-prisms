# Through the Glass — External replication and integration

The external-integration sprint allocated effort provisionally at **60% external replication and integration, 30% controlled experiments, and 10% new methodology**. It exercised released alignment code and checkpoints, independent ARC generators, an existing adaptation implementation, and an external causal-intervention library. The Stage 3 factorial remains the controlled test of executing the donor's rule on a recipient scene. [Current evidence-use sprint](GLASS_H3_RESULTS.md)

| Track | Initial asset | Shared endpoints |
| --- | --- | --- |
| Controlled | Stage 3 specialist and controlled English recipient | Exact recipient answer, inferred rule, donor copying, factual headroom |
| External | RE-ARC, released TRM and MARC tools | Free-running grid exactness, validity, evidence or adaptation budget, training provenance |
| Replication | Platonic Reasoning, model stitching, MIB and pyvene | Released-output parity, matched and shuffled calibration, intervention parity, downstream behavior |

## Platonic Reasoning and Stage 3

The [authors' pinned release](https://github.com/galilai-group/platonic-reasoning) reproduced the five ranked descriptions on **42/42** public gallery windows at both 10 and 100 calibration pairs. The [separate released physics checkpoint](https://huggingface.co/galilai-group/platonic-reasoner-physics) reproduced **42/42** at 100 pairs. The largest cosine discrepancy across all three runs was below 0.00005, consistent with four-decimal storage. This replays the map and retrieval on released Walrus activations. The benchmark's full open-question scores require raw-window encoding and the original language reader and graders beyond this parity check. [Paper](https://arxiv.org/abs/2611.41696) · [Public gallery](https://huggingface.co/spaces/galilai-group/platonic-reasoning)

For the substitution, the archived Stage 3 model supplies its primitive posterior as the anchor. The original ridge implementation maps that posterior into the frozen controlled-English router's state, using 100 independent paired episodes and statistics fitted on calibration alone. The English recipient's learned executor evaluates the mapped rule on its own query. The donor's answer differs from the correct recipient answer.

| Rule intervention | Exact rule and recipient answer |
| --- | ---: |
| Matched map | **62/62** qualified, 62/64 proposed |
| Shuffled map | 0/62 qualified |
| Recipient identity | 0/62 qualified |

The experiment reuses the first controlled router seed and its learned-execution ledger for evaluation. Qualification requires a correct Stage 3 donor rule and correct factual recipient outputs under both rules. It tests the released alignment method on familiar executable operations at an exposed rule interface. The physics text JEPA and generalist reader stay part of the gallery replay. [Controlled result and factorial](GLASS_02_RESULTS.md)

## RE-ARC, MARC adaptation and TRM

The [RE-ARC generator and verifier](https://github.com/michaelhodel/re-arc) agree on all 30 selected pairs across six families. Each provides four demonstration pairs and one unused query. Three families share known parent IDs across the two archived ARC donors. Three lack an exact ID match. Earlier overlap tests found that exact-ID screening can miss equivalent rules, so the latter group establishes fresh sampled instances with provisional family provenance. ConceptARC remains available for concept-level evaluation with identity overlap noted for the TRM release. [Donor provenance](ITERATION_3_SPRINT.md) · [Executable overlap audit](ITERATION_3_DYNAMICS_RESULTS.md) · [ConceptARC](https://arxiv.org/abs/2305.07141)

The laptop test resets SmolLM2-135M for every task and condition, then either leaves it frozen or trains rank-4 LoRA for 12 updates on three demonstrations predicting the omitted fourth. The MARC condition adds the released rotation, flip, transpose, and palette transformations to the per-task fit pool. None of these transformations reproduced a held-out query input. The fixed 80-token decoding cap fits every reference answer. This exercises the released augmenters and per-task leave-one-out idea with the local renderer and PEFT training loop. The full MARC release additionally uses its TorchTune fork, more augmentation, and candidate selection. [MARC upstream](https://github.com/ekinakyurek/marc)

| SmolLM2-135M | Exact grids | Valid grids | Mean answer NLL | Training tokens |
| --- | ---: | ---: | ---: | ---: |
| Frozen | 0/6 | 0/6 | 0.693 | 0 |
| Leave-one-out | 1/6 | 4/6 | 0.377 | 24,708 |
| Leave-one-out with MARC views | 1/6 | 4/6 | 0.384 | 24,238 |

Both adapters solved the same task. The released ARC-AGI-2 **TRM** weights scored 0/6 at each of one and four outer steps on the same cases. That runner uses the mean puzzle embedding for generated tasks and one unaugmented query. The checkpoint's published result uses its own preprocessing, puzzle identities, and inference protocol. TRM remains useful for a faithful replication of that protocol and requires donor qualification before the generated cases are used for transfer. [ARC Prize checkpoint](https://huggingface.co/arcprize/trm_arc_prize_verification)

## Same-family model stitching and an external intervention check

The stitch transfers Qwen2.5-0.5B residuals into Qwen2.5-1.5B on the same tokenizer. It fits an affine activation map with 2,048 calibration tokens and tests the larger suffix on 2,032 next-token decisions from a separate WikiText window. A layer-midpoint swap, shuffled calibration, and recipient state replay set the scale. This is a small-model implementation of the stitching method and its behavioral check. The published 50% result concerns SAE training cost, which has a separate target and protocol. [NeurIPS paper](https://arxiv.org/abs/2506.06609)

| Residual input to the receiving suffix | NLL | Correct next tokens |
| --- | ---: | ---: |
| Small model, native | 3.050 | 914/2,032 |
| Large model, native or identity replay | 2.526 | 1,043/2,032 |
| Matched stitch into layer 14 | 7.240 | 242/2,032 |
| Shuffled stitch into layer 14 | 11.988 | 8/2,032 |
| Matched stitch into layer 18 | 7.633 | 248/2,032 |
| Shuffled stitch into layer 18 | 12.590 | 14/2,032 |

Layer 18 was selected from five large-model positions by rank-32 SVCCA on calibration activations. Matched token pairs gave substantially better transfer than shuffled pairs at both sites. The stitched suffix had much higher loss than either original model at this calibration budget, including at the site selected by representation similarity.

Our native PyTorch swap and `pyvene` 0.1.8 agreed on **all logits and all top tokens in 32/32** MIB public arithmetic contrasts. The intervention patches the final prompt position from the published ones-carry counterfactual at the Qwen2.5-0.5B midpoint. Four cases had the correct first token for both factual inputs. Zero of those four switched to the counterfactual token. This validates the hook against an independent implementation. Causal localization and official benchmark scoring require experiments across intervention sites and variables. [MIB causal-variable track](https://github.com/aaronmueller/MIB/tree/main/MIB-causal-variable-track) · [pyvene](https://github.com/stanfordnlp/pyvene)

## How these results inform the next experiments

- **Alignment and intervention.** Keep the original Platonic ridge, simple affine stitching, and existing DAS as baselines. Use MIB's arithmetic or IOI protocol for a qualified within-model intervention before a same-family small-to-large causal test. DFA supplies a causal alignment comparison once both models have a measured target behavior. Its published results motivate measuring same-family and larger-architecture gaps independently. [Differentiable Faithfulness Alignment](https://proceedings.colm.cc/paper_files/paper/2026/hash/d8a19c815a8bef25e6094e87f963d28e-Abstract-Conference.html)
- **Reasoning acquisition.** Use the official MARC runner as the higher-budget adaptation comparator where its environment and model fit. Retain a direct LoRA arm at matched target-side budget. For compositions, compare atomic training with compound traces at a matched operation exposure budget before adding reinforcement learning. [From Reasoning Traces to Reusable Modules](https://proceedings.mlr.press/v306/kong26c.html)
- **Compounding.** Use a continual-learning matrix with observations after each acquisition. For task \(j\), report the change in its pre-adaptation performance after earlier tasks relative to a matched untrained reference and the change in its retained performance between its own acquisition and the end of the sequence. Also compare log-cost acquisition curves and first-deployment and amortized costs. Run direct sequential training, rehearsal and a matched distillation baseline. Use a DreamCoder library-enabled versus library-disabled comparison as a symbolic positive control for reuse, with search attempts and library construction both charged. Transport and Merge belongs at the standalone integration comparison once a useful computation is qualified. [Continual-learning metrics](https://arxiv.org/abs/1706.08840) · [DreamCoder](https://arxiv.org/abs/2006.08381) · [Transport and Merge](https://proceedings.mlr.press/v306/cui26j.html)

## Reproduce

Use the existing [Iteration 3 assets](configs/iteration3_assets.json) for RE-ARC, TRM, SmolLM2, the small Qwen checkpoint, and WikiText. The [Glass asset lock](configs/glass_external_assets.json) pins the additional public releases. The Stage 3 alignment run also uses the archived specialist and the learned-execution checkpoints from [Glass 02](GLASS_02_RESULTS.md).

```sh
PY=runs/emergence/theta-env/bin/python
$PY -m atlas.glass.external_assets platonic-reasoning platonic-physics platonic-demo marc qwen2.5-1.5b mib-arithmetic
$PY -m atlas.glass.platonic
$PY -m atlas.glass.external_arc generate
$PY -m atlas.glass.external_arc recipient
$PY -m atlas.glass.external_arc trm
$PY -m atlas.glass.stitch
$PY -m atlas.glass.mib_check
```

Raw ledgers under `runs/glass` are named `platonic-replication.json`, `rearc-external-*.json`, `qwen-feature-stitch.json`, and `mib-pyvene-parity.json`. Upstream packages and checkpoints are cached locally under `runs/glass/upstream`.
