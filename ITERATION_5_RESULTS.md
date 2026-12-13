# Iteration 5 — Rule representations in frozen mdlARC

## Audit of Iteration 4

Each cohort proposed 12 pairs. The six factual native exact checks qualified nine pairs in each cohort. The eligible seed lists match the intervention ledgers exactly. Reconstructing the seeded grids reproduced every archived greedy label. The model replay matched all 24 qualification records and all 18 original full-patch and identity outputs. One batched noise replay differed at seed 720610. Rerunning that seed with the original single-case decoding matched all three archived outcomes, including the noise success.

| Decisive cell | Alternate rule | Recipient original | Donor answer | Other output |
| --- | ---: | ---: | ---: | ---: |
| Recurrent full-state patch | 6 | 0 | 0 | 12 |
| Norm-matched noise | 1 | 17 | 0 | 0 |
| Identity | 0 | 18 | 0 | 0 |

The sole noise success was also a patch success. The exact two-sided McNemar test against noise uses five patch-only successes and zero noise-only successes, giving *p* = 0.0625. Against identity it uses six patch-only pairs and zero identity-only pairs, giving *p* = 0.03125. Both tests treat scenes as independent. The two cohorts reused the same panel-selection family.

## Confirmatory replication

The intervention at loops 5 and 6 changed rule application on newly sampled panel scenes and on independently withheld reflection and quarter-turn scenes. The effect varied sharply by rule family. Each row uses 64 proposed scenes. Wilson intervals describe the exact patch rate within each family. Paired tests compare the patch with matched noise within that family.

| Family | Qualified | Exact patch (%) | 95% interval | Patch off-target | Exact noise | Exact identity | Patch vs. noise paired p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Panel | 46/64 | 14/46 (30.4%) | 19.1%–44.8% | 32 | 4 | 0 | 0.0129 |
| Reflection | 63/64 | 61/63 (96.8%) | 89.1%–99.1% | 2 | 0 | 0 | 8.67e-19 |
| Quarter-turn | 64/64 | 64/64 (100.0%) | 94.3%–100.0% | 0 | 0 | 0 | 1.08e-19 |
| Color-swap | 24/64 | 1/24 (4.2%) | 0.7%–20.2% | 20 | 0 | 0 | 1 |

The full patch ran on all 197 qualified pairs. The mean advantage over matched noise, weighting the four families equally, was 55.7 percentage points (0.125 two-sided family sign-flip p).

An off-target output is any native greedy result that matches none of the original, counterfactual, or donor grids. Matched noise produced six off-target grids, one in reflection and five in color swaps. Identity produced none. There were no empty outputs or exact donor-answer copies in this replication. The raw ledgers retain all decoded grids. These tests establish strong intervention effects within the tested geometric families. The family-level sign-flip test has too few independent families to reach 5% significance, even with uniformly positive effects.

## Distributed alignment search

Stanford pyvene 0.1.8 supplied the trainable orthogonal intervention. All checkpoint weights stayed frozen. The screen fit 11 configurations on 12 panel seeds and selected on eight separate panel seeds. Rank 16 reached 8/8 development exact at loops 3–6. The loop-5 joint rank-4, rank-16, rank-64 and rank-128 fits all reached 8/8. The rank-128 alignment (of 1,024 hidden dimensions) had the best decisive development token loss and was selected for the single confirmatory test.

| Family | Qualified | DAS exact | Full patch exact | Random subspace exact | Noise exact | Shuffled exact | Identity exact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Panel | 46 | 46 | 14 | 0 | 0 | 23 | 0 |
| Reflection | 63 | 0 | 61 | 0 | 0 | 0 | 0 |
| Quarter-turn | 64 | 0 | 64 | 0 | 0 | 0 | 0 |
| Color-swap | 24 | 0 | 1 | 0 | 0 | 0 | 0 |

The scene gate passed. The alignment generated 46/46 exact counterfactual grids on held-out panels (95% Wilson interval 92.3%–100%). Clean identity, matched noise and the random subspace always retained the recipient rule. The shuffled arm transferred the alternate rule in all 23 assignments that happened to carry it and retained the recipient rule in the other 23. The comparison with that strongest control gave a two-sided paired *p* of 2.38 × 10⁻⁷.

The family gate failed. Across all 151 entirely withheld pairs the alignment always generated the original recipient grid. There were zero off-target DAS outputs in all 197 pairs. The full-state patch still transferred the alternate rule in 126 withheld pairs, with 22 off-target outputs and three original grids. Subspace noise gave one off-target output on color swaps. The family sign-flip test against each negative control gave *p* = 1 across the three withheld families.

An exploratory reversal reused the same 46 panel scenes with recipient and donor rule roles reversed. The fitted alignment switched all 46 again. Full patching switched 10 and produced 36 off-target outputs. The shuffled arm switched 24, identity switched zero, and matched noise and random subspace each switched one. The 46 reversals are repeated measurements of the scene pool.

## Recurrence under different evidence

The behavioral probe varied demonstration count and order in six new scenes per family, with 14 evidence patterns per scene and six recurrence depths. Exactness here is teacher-forced at the native output tokens. In the conflict rows below two demonstrations support the alternate rule and one supports the original. The 18 observations per depth come from three orderings of the same six scenes.

| Recurrent loops | Panel, two-to-one exact | Reflection, two-to-one exact | Reflection, two-to-one first differing color log odds |
| ---: | ---: | ---: | ---: |
| 1 | 18/18 | 0/18 | +2.81 |
| 2 | 17/18 | 5/18 | +3.63 |
| 3 | 15/18 | 7/18 | +4.38 |
| 4 | 15/18 | 9/18 | +5.43 |
| 5 | 16/18 | 10/18 | +5.69 |
| 6 | 17/18 | 9/18 | +5.22 |

On reflections, extra recurrence increased early preference for the majority-rule answer. Full-output accuracy peaked at 10/18 at loop 5 and fell to 9/18 at loop 6. At loop 6, three consistent reflection demonstrations gave 6/6 exact against 4/6 with one or two. Panel selection already gave 18/18 on these conflicts at loop 1. These measurements motivate family-specific accounts of induction and establish no discrete computational stages.

The selected alignment was also tested on six fresh panel scenes with conflicting evidence. The mean coordinate along the coherent original-to-alternate direction stayed near the fraction of demonstrations supporting the alternate rule across all six loops when demo and query tokens were pooled. At query positions alone, two-to-one support moved from 0.71 at loop 1 to 0.74 at loop 6, with 0.67 at loop 2. One-to-two support moved from 0.38 to 0.41. The query residual around that direction fell from roughly 0.33 at loop 1 to 0.22 at loop 2. The scene-specific coordinates measure movement relative to coherent examples. The existence of competing hypotheses remains untested.

Applying the intervention at loop 5 increased two-to-one alternate-rule exactness from 16/18 to 18/18 at that exit and from 17/18 to 18/18 at loop 6. One conflict stabilized at loop 5 instead of loop 6, and one stabilized at loop 5 where the clean model had no exact late exit. The 18 observations reuse six scenes and the clean model already solved most of them. The selected late site only allowed an acceleration test over the final two exits.

## Frozen recipient qualification

Each entry gives forced-choice exact followed by greedy exact. All four checkpoints remained frozen and saw the same 74 cases and 18 greedy prompts. MLC uses the released MiniSCAN support set and its ten unique queries. Reasoning Gym varies the number of terms and digits. MATH-500 uses eight integer-answer questions per level. Greedy math was capped at 384 tokens. Qwen2.5-0.5B ran in CPU float32. Both Qwen 1.5B checkpoints and Recurrent TinyLlama ran in MPS float16. TinyLlama used eight recurrent steps and the release’s Transformers version.

| Panel | Qwen2.5-0.5B | Qwen2.5-Math-1.5B | DeepSeek-R1-Distill-Qwen-1.5B | Recurrent TinyLlama |
| --- | ---: | ---: | ---: | ---: |
| MLC MiniSCAN | 4/10 · 0/2 | 3/10 · 1/2 | 0/10 · 0/2 | 1/10 · 0/2 |
| Gym, 2 terms × 1 digit | 3/8 · 1/2 | 5/8 · 2/2 | 4/8 · 1/2 | 4/8 · 0/2 |
| Gym, 4 terms × 2 digits | 0/8 · 0/2 | 2/8 · 1/2 | 0/8 · 0/2 | 4/8 · 0/2 |
| Gym, 6 terms × 3 digits | 2/8 · 0/2 | 1/8 · 0/2 | 3/8 · 0/2 | 4/8 · 0/2 |
| MATH-500 level 1 | 3/8 · 0/2 | 3/8 · 2/2 | 6/8 · 0/2 | 2/8 · 0/2 |
| MATH-500 level 2 | 2/8 · 0/2 | 2/8 · 1/2 | 3/8 · 0/2 | 1/8 · 0/2 |
| MATH-500 level 3 | 2/8 · 0/2 | 3/8 · 1/2 | 6/8 · 0/2 | 4/8 · 0/2 |
| MATH-500 level 4 | 5/8 · 0/2 | 3/8 · 0/2 | 5/8 · 0/2 | 1/8 · 0/2 |
| MATH-500 level 5 | 6/8 · 0/2 | 2/8 · 0/2 | 3/8 · 0/2 | 3/8 · 0/2 |

The distilled Qwen scored 23/40 in forced-choice math against 13/40 for its base counterpart. The paired comparison had 12 distill-only and two base-only successes (two-sided *p* = 0.0129). The distilled model hit the 384-token cap without a parseable final answer on all ten greedy math cases. The base scored 4/10 on the same cases. This screen found no teacher–recipient pair with a demonstrated generation advantage across induction tasks. It measured frozen competence and left the ordinary-adaptation prerequisite untested.

## Decision

The panel alignment meets the rule-level gate for this fixture. The three held-out families give a direct boundary on its scope. Keep cross-model mechanism transfer, SmolLM2 induction training, NoT, Theta, and external GPU allocations paused. The prior Theta reconstruction result remains a parameter-space measurement. A behavioral comparison would need a weight update or circuit with a demonstrated causal contribution.

[Plan and reproduction commands](ITERATION_5_PLAN.md)
