# Through the Glass 02 — Recipient diagnosis and controlled causal interchange

**A spatial router's learned rule state can be translated into an independently trained controlled-English router and change how that recipient handles its own scene.** In the learned-execution factorial, a bridge fitted after single-view training switched the rule correctly in 184/184 qualified seed–case evaluations. This result concerns selecting among five familiar primitive operations through a deliberately exposed bottleneck.

## Foundation-model recipient

I recounted the [Glass 01 confirmation ledger](GLASS_01_RESULTS.md). It gives 5/36 for both frozen and adapted Qwen on fresh scenes and 1/36 versus 3/36 on held-out compositions.

The new frozen and direct-adaptation comparison uses fresh fixtures with uniquely identifying demonstrations in the stated rule catalog. Execution and induction ask the same atomic query. Recognition uses the corresponding demonstrations and presents shuffled candidate definitions. Induction asks for the query answer from demonstrations with a glossary and no candidate selection list. Composition uses test pairs excluded from the adaptation program family. The oracle arms supply either the entire program or the exact result of step one and the remaining operation. They keep the same final answer as the composition case.

The Qwen2.5-0.5B pilot uses 12 cases per panel and an identical test set for every adapter. Ordinary joint adaptation uses 32 rank-8 LoRA updates, eight examples for each of the four primary tasks. The label-balanced rerun preserves the underlying training scenes, update order, and optimizer. It reassigns answer letters by consistently renaming cell aliases or reordering recognition options. Greedy scoring requires the model's first token to be the exact answer letter. The separate restricted score ranks only allowed answer letters.

| Diagnostic | Frozen | Ordinary LoRA | Label-balanced LoRA |
| --- | ---: | ---: | ---: |
| Explicit primitive execution | 2/12 | 0/12 | 2/12 |
| Candidate recognition | 0/12 | 5/12 | 2/12 |
| Primitive induction | 2/12 | 0/12 | 3/12 |
| Held-out composition | 2/12 | 2/12 | 1/12 |
| Oracle supplies the program | 3/12 | 2/12 | 3/12 |
| Oracle executes step one and supplies step two | 6/12 | 2/12 | 5/12 |
| Displayed answer before the full board | 3/12 | 0/12 | 4/12 |
| Displayed answer directly before the response | 4/12 | 0/12 | 8/12 |

The ordinary adapter returned `C` on all 96 prompts. Five recognition labels happened to be `C`. Balancing targets within each task cut the training frequency of `C` from 11/32 to 4/32 and restored output variety. It improved proximal answer copying, with four paired gains and zero losses. Explicit execution and composition remain near the frozen baseline. Restricted scoring made little difference. For example, the full-program oracle recovered one additional correct answer under restricted scoring in both frozen and balanced runs. The current prompt and update budget leave enough difficulty in following the response cue and executing a supplied primitive that they cannot isolate an additional induction or composition deficit.

## Controlled recipient and the view objective

The spatial router sees categorical positions on a grid. The English router sees controlled fact strings with named cells such as `link B tag E rank A constraint C move D seen E`. The independently sampled data expose one candidate destination per operation and the observed destination on each demonstration scene. A relation block compares them using contextual activations and a symbol-similarity feature. The routers learn to select a rule through a 12-dimensional bottleneck. Query scenes and query answers are absent from the router state.

Spatial and English fitting pools each have 1,080 distinct episodes. The 360 calibration anchors and 360 test episodes have separate seeds and no shared episode fingerprints with either fitting pool. Each pool is balanced over five rules and nine query outcomes. Three parameter seeds reuse these episode pools. The within-view pairs share the program across scenes. The shuffled pairing randomly reassigns partners. The same-answer control pairs scenes with different rules and the same canonical query label. The cross-view condition adds an alignment loss against a frozen spatial router on the English fitting scenes. All English conditions get the same supervised rule loss and 160-update batch schedule. Cross-view supervision also pays for computing target representations with the spatial router.

A post-hoc affine bridge fits paired anchor activations. Interchange replaces the **recipient's** bottleneck on a fresh scene, then reads the inferred rule through the recipient decoder. The decisive donor has both a different rule and a distinct answer. Controls include identity, direct interchange between raw coordinates, a shuffled-anchor bridge, and an answer-matched bridge with the wrong rule.

| English training | Bridge exact | Raw interchange | Shuffled-anchor bridge | Wrong-rule answer-matched bridge | Raw CKA | Within-rule CKA | Withheld bridge rule |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Single view | 1079/1079 | 318/1079 | 549/1079 | 45/1079 | 0.896 | 0.189 | 904/1078 |
| Within-view matches | 1080/1080 | 319/1080 | 339/1080 | 45/1080 | 0.886 | 0.210 | 885/1078 |
| Shuffled pairs | 1079/1079 | 180/1079 | 507/1079 | 45/1079 | 0.831 | 0.115 | 400/1078 |
| Same answer, different rule | 1079/1079 | 399/1079 | 372/1079 | 45/1079 | 0.790 | 0.109 | 704/1078 |
| Cross-view matches | 1079/1079 | 764/1079 | 246/1079 | 45/1079 | 0.924 | 0.237 | 772/1078 |

The identity intervention switched no decisive case. A bridge calibrated with just one fresh anchor per rule reached 100% on the common eligible set under all five training conditions. Omitting an entire rule from the bridge fit is harder. The last column uses a common eligible set and holds out one rule at a time from bridge calibration, with all five rules still present in encoder training. Single-view training performed best in this small assay. The within-rule centered kernel score removes each rule's mean state before comparing geometry. Most raw geometric similarity reflects the supervised rule classes.

Cross-view supervision increased raw interchange accuracy, but the learned bridges all reached the known-class ceiling, including the independently trained single-view pair. Matched views inside the modality give no measured improvement in calibrated transfer here. The shuffled-anchor control is sometimes successful because its fitted linear map can accidentally retain agreement in a task with five classes. The answer-matched wrong-rule control is much weaker.

## Learned-execution confirmation

The first assay provides verified candidate executions. The confirmation supplies candidate destinations from two learned executors while keeping the existing routers and bridge calibration on verified facts. The spatial side uses the archived Stage 3 library. The English side trains a fresh field-matched transformer on parsed English board descriptions from 19,200 separate training scenes. The parser reconstructs declared field values and positions. Transition prediction is learned. The executor gets 2,304/2,304 on each of four primitives and 2,024/2,304 on comparison on a separate primitive test. The 1,600 unique confirmation scenes were checked against both executor training sets, including all 31,600 archived spatial fitting scenes, with zero overlaps.

The same held-out affine bridge now receives source representations formed from learned demonstration executions. The target runs the inferred rule with its own learned executor on its own query. The decisive test proposes 64 factorial groups. Qualification requires both coherent recipient rule-and-answer outputs and all four donor rule-and-answer outputs to pass before any interchange is counted.

| English training | All proposed, aligned | Qualified, aligned | Direct on common cases | Shuffled on common cases |
| --- | ---: | ---: | ---: | ---: |
| Single view | 186/192 | 184/184 | 54/181 | 52/181 |
| Within-view matches | 186/192 | 183/183 | 48/181 | 42/181 |
| Shuffled pairs | 186/192 | 182/182 | 49/181 | 51/181 |
| Same answer, different rule | 186/192 | 183/183 | 65/181 | 49/181 |
| Cross-view matches | 186/192 | 184/184 | 125/181 | 43/181 |

All five aligned conditions switched all 181 decisive evaluations in the common eligible set. Identity and the answer-matched wrong-rule map each switched 0/181. No aligned decisive success was a donor-answer copy. The 192 seed–case evaluations come from 64 scenes tested with three router seeds. Both executors were held fixed across the seed and view comparisons.

## Research decision

A causal bridge now has a positive control outside a single trained model. Its scope is five familiar primitives, a fixed candidate schema, explicit operation supervision, an engineered bottleneck and known-class calibration. The experiment establishes local transfer of inferred operation selection. Composition, reduced training cost, and accelerated later acquisition have their own endpoints and remain open. Explicit cross-view pairing is most promising here for making the raw latents directly interchangeable. The post-hoc bridge reaches the same calibrated ceiling after single-view training.

The next gate is a donor intervention that helps a recipient use its own evidence on a withheld composition or rule family. Test against an ordinary learning baseline and a donor that supports the opposing rule. Advance to standalone integration once there is a computation with a measured learning benefit to preserve. Qwen remains a separate external-validity track. Theta and Network of Theseus stay deferred.

## Reproduce

Use the checked-in Stage 3 training code and its seed-zero specialist checkpoint for the native spatial executor. Outputs and controlled checkpoints are written to `runs/glass`.

```sh
.venv/bin/python -m atlas.glass.views
.venv/bin/python -m atlas.glass.view_analysis
.venv/bin/python -m atlas.glass.native_views
runs/emergence/theta-env/bin/python -m atlas.glass.decompose
runs/emergence/theta-env/bin/python -m atlas.glass.decompose --format-only
runs/emergence/theta-env/bin/python -m atlas.glass.decompose --balanced
runs/emergence/theta-env/bin/python -m atlas.glass.decompose --balanced --format-only
```

The controlled prediction ledgers are `view-alignment.json` and `native-view-alignment.json`, with calibration and geometry in `view-analysis.json`. The Qwen ledgers record per-case greedy and restricted predictions in `decomposition*.json`, with the exact prompts in `decomposition-prompts*.json`.

[Through the Glass](THROUGH_THE_GLASS.md) · [Matched-view benchmark](GLASS_01_RESULTS.md) · [Controlled router code](atlas/glass/views.py) · [Learned execution assay](atlas/glass/native_views.py)
