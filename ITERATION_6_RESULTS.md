# Iteration 6 — Acquiring rules from evidence

The primary question is whether an intervention improves the use of new evidence across rule families. Earlier panel selection and the family-specific alignments provide reference points. All checkpoints remained frozen.

## Evidence integration and acquisition curves

Upstream Algorithmic Core Extraction (ACE) and pyvene each produced a rank-16 candidate intervention at loop 4. In each fold the intervention was fitted on three families and tested on six fresh scenes from the fourth. The score integrates native greedy exact accuracy over zero through three informative demonstrations, with the prompt length held fixed. 0–1 is the normalized range of AULC. [ACE method](https://arxiv.org/html/2602.22600v3)

| Held-out family | Clean AULC | ACE gain | ACE random | DAS gain | DAS random |
| --- | ---: | ---: | ---: | ---: | ---: |
| Panel | 0.944 | 0.944 | 0.944 | 0.944 | 0.944 |
| Reflection | 0.833 | 0.889 | 0.833 | 0.833 | 0.833 |
| Quarter-turn | 0.889 | 0.889 | 0.889 | 0.889 | 0.889 |
| Color-swap | 0.639 | 0.639 | 0.694 | 0.639 | 0.639 |
| **Mean** | 0.826 | 0.840 | 0.840 | 0.826 | 0.826 |

After one informative example, ACE went from 21/24 to 22/24. Its norm-matched random control also reached 22/24. ACE's additional success was in reflection. The random control picked up a different scene in color swap. DAS gain matched clean at 21/24. The ACE and DAS gains left all 24 matched irrelevant outputs unchanged. Absolute ACE keep and remove each gave 20/24 after one informative example, so this site and rank did not satisfy joint necessity and sufficiency.

In the 24-scene conflict stress set, each prompt retained one corrupted earlier demonstration and one truthful one. The informative replacement broke the tie with a second truthful demonstration. Clean, ACE gain, DAS gain, full gain and both matched random directions each scored 14/24. ACE gain left every matched irrelevant output unchanged. DAS gain changed one. No acquisition advantage survived the controls. Panel and quarter-turn were already at ceiling after one uncorrupted informative example in the simpler test.

## Hypothesis revision across recurrence

Eight rotation scenes began with demonstrations compatible with clockwise, counterclockwise and half-turn rules. A partially diagnostic example ruled out the half-turn. A fully diagnostic example identified the intended quarter-turn. The query stayed fixed. Each row compares the same scenes under three evidence patterns. The reported mass is normalized over three candidate outputs.

| Exit | Half-turn mass with three ambiguous examples | Half-turn mass after partial evidence | Target exact with full evidence |
| ---: | ---: | ---: | ---: |
| 1 | 32.7% | 26.6% | 5/8 |
| 3 | 63.3% | 14.3% | 8/8 |
| 6 | 47.8% | 5.1% | 8/8 |

Moving the fully diagnostic demonstration to the start gave 8/8 exact at exit 6 as well. With only partial evidence, the native identity condition produced the target grid in 5/8 scenes. Patching demonstration tokens from independently sampled donors that supplied the decisive evidence increased this to 8/8 at each of loops 3 and 5. Donors supporting the other quarter-turn switched to that operation in 7/8 at loop 3 and 8/8 at loop 5. No donor answer was copied. Matched noise produced the target in 4/8.

The two-way intervention demonstrates response to disambiguating evidence. The candidate-conditioned scores measure support for possible outputs. Direct evidence that mdlARC stores several distinct hypotheses simultaneously remains open.

## Family geometry and shared alignments

Each of the four rank-64 individual alignments was fitted on 12 qualified scenes and evaluated on 16 fresh scenes per family. The table gives exact native greedy rule switches with a different donor answer. Identity and rank-matched random controls scored zero throughout.

| Fit family | Panel | Reflection | Quarter-turn | Color swap |
| --- | ---: | ---: | ---: | ---: |
| Panel | 16/16 | 0/16 | 0/16 | 0/16 |
| Reflection | 0/16 | 11/16 | 1/16 | 0/16 |
| Quarter-turn | 0/16 | 0/16 | 15/16 | 0/16 |
| Color-swap | 0/16 | 0/16 | 0/16 | 0/16 |
| Full patch | 7/16 | 16/16 | 16/16 | 0/16 |

The individual matrix had one successful cross-family interchange in 192 attempts. Six family-pair comparisons provide little leverage to relate the geometry to behavioral transfer. The equal-rank isotropic overlap reference here is 6.25%.

| Family pair | Projection overlap | Mean principal angle |
| --- | ---: | ---: |
| panel / reflection | 6.79% | 77.1° |
| panel / quarter-turn | 6.79% | 77.1° |
| panel / color-swap | 7.13% | 76.7° |
| reflection / quarter-turn | 8.61% | 75.6° |
| reflection / color-swap | 6.91% | 76.9° |
| quarter-turn / color-swap | 6.79% | 77.0° |

The bounded shared-alignment experiment held out reflection and color swap in separate folds. Shared, shared-plus-residual, and context-gated alignments each scored 0/16 in both holdouts. Full-state patching still scored 16/16 on reflection. It also scored 0/16 on these new color-swap cases, which makes that holdout a weak test of compact alignment. With two held-out families, the sign-flip test cannot reach 5% significance.

On familiar test families, the shared-plus-residual fit switched 16/16 panels, 15/16 reflections and 16/16 quarter-turns. Using the same checkpoints' shared components alone, the counts were 14/16, 5/16 and 8/16. This measures the benefit of an available family residual within these fits. It leaves the question of a reusable rule-acquisition mechanism open.

## Weight-block localization

The screen nominated the loop-5 output projections in physical attention blocks 3 and 2. On 12 fresh panel pairs, partial module suppression, learned-coordinate weight projection and Frobenius-matched random projection all preserved 12/12 donor factual exact and 12/12 learned causal swaps. Removing the learned coordinates from the recipient activation itself changed which panel was selected in 4/12. Its norm-matched random control changed none. The weight tests provide no necessary block among the two candidates at the tested site and strength. The activation result leaves open distributed computation and recovery through later blocks.

## Frozen Qwen checkpoint pair

The earlier forced-choice advantage did not replicate on 216 fresh, paired questions.

| Scoring | Base exact | Distill exact | Paired two-sided p |
| --- | ---: | ---: | ---: |
| Primary answer order | 82/216 | 66/216 | 0.0764 |
| Exact in both answer orders | 36/216 | 23/216 | 0.0470 |

Primary MATH-500 results were 41/120 for the base and 34/120 for distill. The counts concern constrained recognition in the shared prompt. The order-stable result is a secondary comparison.

The open-answer pilot used eight stratified questions from that same 216-item set, with identical questions across checkpoints. Both models used the original unquantized weights and local MLX decoding. The distilled model used its release chat format with a reasoning prefix. The base used a completion prompt. Each row scores a prefix of the same run per question and reports the mean number of tokens consumed at that prefix.

| Generated-token ceiling | Base exact | Base mean tokens | Distill exact | Distill mean tokens |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 5/8 | 396 | 5/8 | 421 |
| 2,048 | 5/8 | 427 | 7/8 | 726 |
| 8,192 | 5/8 | 427 | 7/8 | 1,494 |

The distilled model got two additional answers after 512 tokens, at 632 and 1,302 tokens. Its final unsolved problem consumed all 8,192 tokens. The base kept its 4,096-token native context and stopped on all eight rows within 756 generated tokens, so their observed outcomes carry through the higher-budget columns. Total generation time was 136 seconds for the base and 767 seconds for distill, measured on the laptop and including prefill. The traces consumed 3,415 and 11,954 generated tokens respectively. At 2,048 tokens, two paired questions favored distill and zero favored the base (two-sided paired *p* = 0.50). The sample supports measuring longer budgets and remains a pilot for the checkpoint comparison. Raw results are generated as `runs/iteration6/inference-budget-mlx.json`.

## Decision

The recurrence interventions establish control over how decisive rotation evidence affects the chosen operation on these scenes. The ACE and DAS gains showed no reproducible advantage over the matched controls on the acquisition endpoints. Shared alignments failed the tested reflection holdout, and the weight screen left the required localization gate open. Cross-model mechanism transfer, Theta, NoT, and SmolLM2 adaptation remain paused. The next program milestone is a verifier-backed matched-view benchmark and a pair that qualifies under ordinary adaptation. [Through the Glass](THROUGH_THE_GLASS.md)

[Updated plan and reproduction commands](ITERATION_6_PLAN.md)
