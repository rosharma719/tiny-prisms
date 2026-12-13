# Through the Glass 01 — Matched views and task qualification

The first local milestone uses the existing Stage 3 transition grammar. Each scene contains the same card relations in a spatial table, an executable data expression, and controlled English. The specialist fitting split exposes the non-language views. The recipient fitting split exposes English. Evaluation includes paired English paraphrases on identical scenes and query starts.

## Benchmark and verification

| Cohort | Episodes | Purpose |
| --- | ---: | --- |
| Specialist and recipient fitting pools | 256 each | Disjoint scenes with the same program grammar |
| Development, fresh, renderer change, held-out composition, depth, constructible, new operation, ambiguity | 48 each | Dedicated splits with independent scene seeds |
| Factorial | 48 groups | Cross donor rule and donor answer while holding the recipient query fixed |

Each prompt exposes demonstrations and one query. The answer key, latent program, and compatible-program counts are stored outside the model input. Random entity aliases are consistent within an episode. The score fields preserve within-scene order because the native comparison rule uses order alone.

All 781 checked programs had distinct output signatures across all nine starts in 128 independently sampled witness scenes. The stored-file audit verified 5,536 distinct physical scenes and 2,736 rendered episodes. Parsing each view recovered the same scene and respected the native transition semantics. The reconstructed seed-zero specialist fitting stream comprised 31,600 scenes with zero matches to the generated set. Released Qwen's upstream training exposure is unknown.

The verifier enumerates all 780 known programs through depth four. It found one compatible program on 20/48 fresh episodes, multiple programs with a common answer on 12/48, and multiple possible answers on 16/48. The deliberately ambiguous split contains 48/48 queries with multiple possible answers. All 48 new-operation episodes fall outside the known grammar on their demonstrations. The factorial audit verifies independent donor scenes and three distinct designated answers in each group. With three demonstrations the grammar identifies the fresh query answer in 6/48 cases and the composition query answer in 11/48. With four demonstrations these become 32/48 and 31/48. For the novel split the verifier excludes every known program in 22/48 cases at three demonstrations and 48/48 at four.

The original frozen specialist passed all six factual checks in 48/48 factorial groups. I replayed the donor router's selected program on the recipient's learned transition maps. It produced the correct recipient answer in all 48 cases of each factorial arm, including 48/48 when both rule and answer differed. Zero in the decisive arm copied the donor's distinct answer. This checks the assay within the Stage 3 routing system. The intervention acts on an explicit program choice and supplies a positive control for future learned-state interventions.

## Initial qualification

This is a bounded screen with the first 12 cases in each panel. The specialist uses the archived Stage 3 seed-zero library and router. The Qwen2.5-0.5B checkpoint is evaluated frozen and after 32 direct rank-eight LoRA updates on answer-identifiable recipient episodes. The model sees compact English instructions and tabular scene facts with the same verified fields. The reordered view changes the field order and its legend. Each example is decoded separately to reduce the cost of long padded batches. The model produces a single native next token, which is then scored as a valid entity letter and for exact correctness. Ranking within the nine permissible letters is a secondary metric. The two renderer columns reuse the same scenes and are paired observations.

The adapter trained 540,672 parameters on 32 unique episodes and processed 37,838 input tokens. The compact single-sequence screen took 611 seconds including the evaluations. An initial verbose batched attempt was stopped before it produced a complete frozen result.

| Panel | Frozen specialist | Symbolic | Qwen frozen | Qwen direct LoRA |
| --- | ---: | ---: | ---: | ---: |
| Development | 12/12 | 12/12 | 1/12 | 2/12 |
| Fresh scenes | 12/12 | 12/12 | 2/12 | 6/12 |
| Same renderer scenes, original field order | 11/12 | 12/12 | 1/12 | 2/12 |
| Same renderer scenes, reordered fields | 11/12 | 12/12 | 2/12 | 3/12 |
| Held-out composition | 12/12 | 12/12 | 2/12 | 2/12 |
| Deeper rules | 12/12 | 12/12 | 2/12 | 0/12 |
| Longer constructible rules | 8/12 | 9/12 | 1/12 | 2/12 |
| New operation | 1/12 | 0/12 | 0/12 | 0/12 |

On fresh scenes, adaptation added four exact answers with no reversals, giving a two-sided paired *p* of 0.125. Validity was 96/96 in both arms. The forced-choice score on held-out composition moved from 2/12 to 3/12 while native exact stayed at 2/12. Both Qwen runs scored 0/12 on the new operation. The specialist scored 1/12. The known symbolic grammar abstained on all 12 novel episodes. Adding the novel operation to that grammar gave 12/12.

I reloaded the saved adapter for two diagnostics. It scored 4/12 on training examples it had seen, up from 2/12 for frozen Qwen. Without demonstrations on the same fresh scenes, it scored 3/12, up from 2/12. These are small, paired diagnostics for how much of the fresh gain depends on demonstration evidence.

### Locked-adapter confirmation

The frozen checkpoint and the saved adapter were evaluated on all 36 unused cases in each split. Both arms emitted a valid label on all 72 cases.

| Unused cases | Frozen exact | Adapted exact | Adapted-only / frozen-only | Paired two-sided *p* |
| --- | ---: | ---: | ---: | ---: |
| Fresh scenes | 5/36 | 5/36 | 3 / 3 | 1.000 |
| Held-out composition | 1/36 | 3/36 | 2 / 0 | 0.500 |

Among answer-identifiable cases, fresh exact was 2/24 versus 4/24 (paired *p* = 0.625), and composition exact was 0/25 versus 2/25. The held-out confirmation provides insufficient evidence that this direct adaptation recipe improves the recipient reliably. The benchmark and specialist control clear the assay milestone. Recipient qualification remains open for the cross-model bridge experiments.

## Reproduce

From the root of the repository, use the archived Stage 3 checkpoint and the existing Iteration 5 Python environment for Qwen. Data manifests, raw predictions, and any direct adapter are written under `runs/glass`.

```sh
.venv/bin/python -m atlas.glass.benchmark
.venv/bin/python -m atlas.glass.audit
.venv/bin/python -m atlas.glass.qualify --factorial-only
runs/emergence/theta-env/bin/python -m atlas.glass.qualify --limit 12 --batch 1
runs/emergence/theta-env/bin/python -m atlas.glass.qualify --adapter-check
runs/emergence/theta-env/bin/python -m atlas.glass.qualify --confirm
```

[Research program](THROUGH_THE_GLASS.md) · [Benchmark source](atlas/glass/benchmark.py) · [Verifier](atlas/glass/audit.py) · [Qualification runner](atlas/glass/qualify.py)
