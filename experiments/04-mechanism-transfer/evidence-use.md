# Language-native acquisition and evidence use

This experiment measures how a recipient uses its own evidence. It combines language-native qualification, evidence-use interventions, matched-view ablations, independent rule-transfer replication, and an external ARC compatibility check.

## Recipient qualification

The initial panel uses four two-input arithmetic families. The prompt names two candidate formulas and presents 16 observations. The evidence schedule replaces 0, 1, 2, 4, 8 or 16 ambiguous observations with observations that discriminate the formulas. An irrelevant control replaces one ambiguous observation with another. Explicit execution supplies the correct formula. Every query distinguishes the two formulas. The first integer in the generated answer is scored against the verifier.

| Checkpoint | Explicit | 0 | 1 | 2 | 4 | 8 | 16 | Irrelevant |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-0.5B | 13/32 | 7/32 | 6/32 | 6/32 | 6/32 | 5/32 | 6/32 | 8/32 |
| Qwen2.5-Math-1.5B | 25/32 | 18/32 | 14/32 | 14/32 | 20/32 | 18/32 | 17/32 | 14/32 |

On the two planned recipient families, minimum/maximum and a two-step variant, the math checkpoint executed 11/16 explicit queries and moved from 9/16 at zero to 10/16 at 16 informative examples. The intervention runner requires at least 75% explicit execution and at least 12.5 points of ordinary evidence gain on the recipient families. The initial binary panel fell short of both gates.

The unary panel moved to ordinary function completion with two candidate recipes and explicitly supplied numeric examples. There are four families of six queries each. Within each episode every example uses a distinct input and excludes the query input. The irrelevant condition adds an input whose output is undeclared.

| Qwen2.5-Math-1.5B | Explicit | 0 | 1 | 2 | 4 | 8 | 16 | Irrelevant |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All unary families | 24/24 | 7/24 | 11/24 | 19/24 | 21/24 | 17/24 | 16/24 | 8/24 |
| Scaling and quotient | 12/12 | 3/12 | 6/12 | 10/12 | 11/12 | 9/12 | 8/12 | 5/12 |

The unary recipient families passed the gate. The count response is non-monotonic, so the intervention uses integrated accuracy across the full curve. Its queries and example values come from a disjoint numerical fold.

On a fresh binary fold, 32 ordinary rank-8 LoRA updates used 5,022 prompt and answer tokens. The fitting and test folds use disjoint diagnostic input pairs and may share ambiguous inputs. Across all four families, explicit execution remained 26/32. Sixteen-shot accuracy moved from 20/32 to 22/32. On the planned recipient families alone, explicit execution stayed at 13/16 and sixteen-shot accuracy went from 13/16 to 11/16. The binary intervention stayed closed after the initial screening failure. The follow-up shows that binary qualification is sensitive to the sample and that this adaptation run did not improve the target subset at the final evidence count.

## Independent causal replication and good views

The previous external ridge result was 62/62 qualified and 62/64 proposed. A replay exposed both exclusions in the raw ledger. Cases 51 and 56 failed the recipient's factual alternate-rule output, while their donor rule and original recipient output passed. The independent replay repeated the substitution on fresh factorial scenes with archived Stage 3 seeds 1 and 2, independently initialized English routers and independently fitted English executors. There were 120 paired calibration episodes and 64 proposed test groups shared across the two model lineages. The replay screened both calibration and test scenes against the corresponding archived Stage 3 and new English executor fitting data. The donor's rule and answer differed from the recipient's original rule and both recipient answers. Qualification again required correct factual recipient outputs under both rules and the correct Stage 3 donor rule.

| English training | Matched bridge, qualified | Matched bridge, all proposed | Shuffled bridge, qualified | Withheld calibration rule, qualified |
| --- | ---: | ---: | ---: | ---: |
| Single view | 122/122 | 127/128 | 24/122 | 62/122 |
| Within-view matches | 123/123 | 127/128 | 25/123 | 39/123 |
| Shuffled training pairs | 121/121 | 127/128 | 11/121 | 89/121 |
| Same answer, different rule | 121/121 | 127/128 | 37/121 | 76/121 |
| Cross-view matches | 125/125 | 127/128 | 25/125 | 101/125 |

Each withheld-rule fit excludes all paired anchors for that operation, including their contribution to normalization. The rule remains present in both models' training. The column tests generalization of the **map** across held-out correspondence classes. On the 121 seed–scene evaluations shared by all five conditions, cross-view matches scored 98, shuffled training pairs 89, same-answer pairs 76, single view 62, and within-view matches 39. Shuffled training pairs reached 63/63 in one lineage and 26/58 in the other. The familiar rule result is stable across lineages. Two lineages and five familiar classes give limited evidence about which view objective generalizes best.

## Evidence-use transfer

The intervention reads a contrast between informative and irrelevant donor evidence at the final evidence token, before any query tokens. The recipient query and its ground truth never enter fitting. The diagnostic compares ordinary learning with the recipient's own evidence update projected onto a donor-derived direction, an ordinary single-view contrast, a norm-matched random direction, a donor contrast with shuffled signs, and a direct donor update from an episode supporting an opposing recipe. The donor and recipient use disjoint recipe families. The alternate donor has a third query answer, allowing a separate copying check.

Donor contrasts use addition and subtraction recipes. Recipient cases use multiplying or dividing by two or three. The 16 test cases use a numerical fold separate from unary qualification. Both sides use the same frozen Qwen2.5-Math-1.5B checkpoint. This tests whether an intervention can improve cross-family evidence use within that model. The learned direction is fitted on donor prefixes and the intervention takes place only at inference time.

| Intervention | 0 | 1 | 2 | 4 | 8 | 16 | Log-cost AULC | Irrelevant |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary learning | 10/16 | 13/16 | 14/16 | 13/16 | 14/16 | 15/16 | 82.72% | 7/16 |
| Matched-view direction | 10/16 | 13/16 | 14/16 | 13/16 | 14/16 | 15/16 | 82.72% | 8/16 |
| Single-view direction | 10/16 | 13/16 | 14/16 | 13/16 | 14/16 | 15/16 | 82.72% | 7/16 |
| Norm-matched random direction | 10/16 | 13/16 | 13/16 | 13/16 | 13/16 | 15/16 | 80.36% | 7/16 |
| Shuffled-sign contrast | 10/16 | 13/16 | 12/16 | 13/16 | 14/16 | 15/16 | 80.70% | 8/16 |
| Opposing donor update | 10/16 | 13/16 | 14/16 | 13/16 | 14/16 | 15/16 | 82.72% | 8/16 |

AULC is the trapezoidal area against log₂(1 + demonstrations), normalized by the log-cost range. Every parsed prediction on the main curve was identical between ordinary learning and all three donor-derived interventions with unshuffled contrasts. The interventions applied nonzero shifts at every informative count. The matched-view shift had mean L2 norm 12.47 and range 5.49–21.76. No arm returned the opposing donor's unused answer. Beating the random and shuffled controls here reflects their performance loss. The donor interventions showed no acceleration over ordinary learning on this cohort. The small, same-checkpoint test with near-ceiling accuracy after early evidence leaves the broader H3 claim open.

## External ARC compatibility and audit

Replaying the published ARC-AGI-2 preprocessing order recovered 1,191,730 puzzle IDs, exactly matching the released TRM embedding table's row count. The runner retained only identifiers and checked the pinned checkpoint before selecting embedding rows. In an eight-task, 12-query public smoke test, the recovered identity embeddings changed all 12 predictions at one and four outer steps relative to the mean-embedding fallback. Exactness remained 0/12 at both depths under both settings. The replay uses one unaugmented view and exposed public tasks. Matching the table size and changing predictions verify a working interface under the recovered mapping. Assessment of the published benchmark score still requires the original augmented inference and selection protocol. [TRM release](https://huggingface.co/arcprize/trm_arc_prize_verification)

## Reproduce

```sh
GLASS_PYTHON=runs/emergence/theta-env/bin/python
$GLASS_PYTHON -m atlas.glass.arithmetic
$GLASS_PYTHON -m atlas.glass.arithmetic --models math --adapt --seed 120617
$GLASS_PYTHON -m atlas.glass.arithmetic --models math --unary --cases 6 --seed 120718
$GLASS_PYTHON -m atlas.glass.arithmetic_transfer --unary --qualification runs/glass/arithmetic-qualification-120718-unary.json
$GLASS_PYTHON -m atlas.glass.replicate
$GLASS_PYTHON -m atlas.glass.trm_ids
```

The raw ledgers include exact prompts and predictions for qualification, per-case intervention outcomes and shift norms, the original ridge exclusions, and both TRM predictions for each query. Unary qualification (`runs/glass/arithmetic-qualification-120718-unary.json`) · Evidence-use intervention (`runs/glass/arithmetic-transfer-math-unary.json`) · Original ridge qualifications (`runs/glass/platonic-replication.json`) · Independent ridge replay (`runs/glass/platonic-independent-replication.json`) · TRM mapping and predictions (`runs/glass/trm-native-id-map.json`)

Model releases and external alignment code use the existing locks. [External assets](../../configs/glass_external_assets.json) · [Iteration 3 assets](../../configs/iteration3_assets.json) · [Controlled interchange](causal-interchange.md) · [External replication](external-replication.md)
