# ARC-to-LLM graft — First local sprint

This is the first engineering and capability screen for the [ARC-to-language evaluation protocol](protocol.md). It tests the released 99.8M-parameter Looped mdlARC and a frozen Qwen3-0.6B decoder using the published Latent Recurrent Thoughts embedding prefix interface. The [follow-up representation and decoding audit](representation-audit.md) tests alternatives to pooling and supplies Qwen with the correct grid as an output control.

## Exposure and split audit

The official repository contains 1,000 training and 120 public evaluation tasks. Our checkpoint audit found all 120 public families and all 167 public evaluation query-answer pairs in original puzzle payloads in the named donor archive. The local full donor replay uses the previous small-input cohort of eight official public tasks and 12 queries. The screened panel uses one instance each from 20 ARC-TGI ARC-Mini families whose IDs and sampled pairs were previously screened and whose tested pairs had no full match among known RE-ARC verifiers. Undocumented and semantic overlap remain unresolved. ARC-Mini serves as a separate transfer diagnostic. [Official benchmark](https://github.com/arcprize/ARC-AGI-2) · [Donor corpus audit](../03-pretrained-reasoners/donor-replay.md) · [Semantic screening](../03-pretrained-reasoners/recipient-and-recurrence.md) · [ARC-TGI](https://arxiv.org/abs/2603.05099)

The pilot fixes 48 eligible interface-fit families from the official training split and 32 separate evaluation queries. To fit several recipient baselines locally, it uses the 12 shortest interface fitting episodes by the cell count of the available input, including demonstration outputs. It selects one query per family for the four shortest exposed and six shortest screened families. Case selection used only the size of the available input. Tests remain separate by family from interface fitting.

## Donor replay

| Released decoder condition | Public ARC-AGI-2 exposed | ARC-TGI screened | Output cap |
| --- | ---: | ---: | ---: |
| Six loops, one identity view, full local donor panel | 10/12 queries, 6/8 all-query tasks | 11/20 queries | 192 |
| One loop, one identity view, recipient pilot cases | 0/4 | 4/6 | 112 |
| Six loops, two augmented views, four-case smoke | 2/2 | 1/2 | 112 |

The full six-loop replay took 409.6 seconds on MPS. One exposed and two screened predictions reached the cap without a terminator. Six-loop identity predictions on the ten paired recipient cases were 4/4 exposed and 3/6 screened. The one-loop and six-loop decodes used different caps, so these are paired operational comparisons at the recorded budgets. Two-view top-two voting matched top-one exactness on the four cases run. Six-loop identity decoding also reached 11/12 on the compact interface-fit cohort, which supplies the answer-distillation targets.

The local run used the upstream ARC serializer, cached decoder and inverse-augmentation voting. The submitted 37.08% Kaggle result used hidden tasks, test-time training, a larger view budget, and four L4s. [Competition recipe](https://github.com/mvakde/mdlARC/blob/79fc7bbd8fb7cc109cc9326cb5601b436a94cc75/kaggle_submissions/notebooks/submit_d1024_e440_ddp4_ft180.ipynb)

A separate four-case leave-one-demonstration-out diagnostic fitted the donor output head in eight updates per puzzle, with the recurrent body frozen and the head reset between puzzles. The fitted and original heads both solved 3/4 at the same cap and view count. This probes one cheap form of test-time adaptation and leaves the competition fine-tuning procedure unreplicated.

## Frozen-decoder graft and conventional baselines

The trained branch uses the actual released recurrence, operating on the ARC prompt with its query output removed before native serialization. It collects four thought slots from loops 1, 2, 4 and 6, using the boundary and mean query state. An interface projects those states into the LRT continuous-prefix decoder. The random-core condition replaces all weights in the repeated block span while preserving the surrounding donor stem and the interface shape. The scratch condition trains the released LRT proposer and refiner at a reduced width. The matched-view initialization fits an initial projection on paired native and textual scenes before the same supervised updates. The distillation controls use the donor's decoded grids or the teacher's color distributions at answer positions on fitting data. Direct LoRA uses the original correct grids. [LRT release](https://github.com/czl-david/latent-recurrent-thoughts/tree/1113bfbb12de8a9d4703f98a37eef2ffcc566a7c)

Every fitted arm uses eight optimization steps on the same eight cases, in the same order. The frozen and tool conditions use the released recipient weights as-is. The compact capability endpoint uses free-running exact grids with an initial 96-token cap, accompanied by token-level teacher-forced NLL, valid-grid counts, and a 256-token WikiText retention smoke. Two exposed reference completions require 111 and 139 tokens. The cap audit replays truncated cases up to 160 tokens. The query output shape and layout are absent from the decoder input. The caller bypasses ARC modules on ordinary text, so the retention smoke checks the base text path and any global change caused by LoRA.

| Condition | Exposed exact | Screened exact | Valid grids at 96 tokens | Mean answer NLL | WikiText NLL | Trainable parameters |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Native mdlARC, direct output at 192 tokens | 4/4 | 3/6 | — | — | — | 0 |
| Frozen Qwen | 0/4 | 0/6 | 8/10 | 0.729 | 3.356 | 0 |
| Pretrained core graft | 0/4 | 0/6 | 8/10 | 0.663 | 3.356 | 396,480 |
| Randomized core, same interface | 0/4 | 0/6 | 0/10 | 1.240 | 3.356 | 396,480 |
| LRT trained from scratch | 0/4 | 0/6 | 8/10 | 0.692 | 3.356 | 581,504 |
| Matched-view initialized graft | 0/4 | 0/6 | 0/10 | 2.405 | 3.356 | 396,480 |
| Direct LoRA | 0/4 | 3/6 | 7/10 | 0.433 | 3.320 | 573,440 |
| Trace distillation | 0/4 | 1/6 | 8/10 | 0.411 | 3.319 | 573,440 |
| Frozen Qwen with the solver's proposed grid | 0/4 | 1/6 | 8/10 | 0.325 | 3.356 | 0 |

The pretrained graft improved mean answer likelihood relative to the frozen Qwen, randomized donor, and newly trained LRT controls. It solved zero exact grids, including after the longer decode. Direct LoRA solved three screened tasks on which the frozen recipient failed. The matched-view initialization degraded both answer likelihood and formatting in this implementation. The graft and randomized control used the same frozen donor architecture, input and trainable interface. The comparison matched fitting examples and update count. Donor, scratch and direct routes used different inference compute. Caching both cores' prefixes for 22 cases took 63.7 seconds in total. Recipient timing excludes that preprocessing.

The live pipeline reloaded the pinned native model and the trained projection, built the prefix from raw examples, and generated two grids locally. Both prefixes matched the cached path exactly. This verifies the end-to-end wiring and the absence of a separately called solver at generation time. The closest inference comparison within this experiment is therefore the pretrained donor against its randomized core. The WikiText smoke measures short-text likelihood through the bypassed language path and reflects the effects of globally applied LoRA.

Answer distillation hit non-finite gradients on two bfloat16 MPS attempts. The float32 comparison repeated all three LoRA-based conditions on the same device with the same fitting cases and order. Both precision settings are reported. The answer-distillation teacher supplied the correct target on seven of the eight fitting examples and supplied a different target on one. This pilot offers a limited test of whether answer distillation adds supervision beyond fitting to ground truth.

| Float32 control | Exposed exact | Screened exact | Valid grids at 96 tokens | Mean answer NLL | WikiText NLL |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct LoRA | 0/4 | 1/6 | 8/10 | 0.408 | 3.321 |
| Answer distillation | 0/4 | 2/6 | 7/10 | 0.407 | 3.311 |
| Trace distillation | 0/4 | 1/6 | 8/10 | 0.410 | 3.321 |

Extending truncated generations to 160 tokens changed format validity but left every arm's exact count unchanged. In bfloat16, valid grids increased from eight to nine for the graft and from eight to ten for frozen Qwen. In float32, direct LoRA and trace distillation each finished with nine valid grids and answer distillation finished with eight. The change from three screened solves with bfloat16 LoRA to one with float32 LoRA makes precision part of the result. The float32 answer-distillation advantage was one puzzle on this six-family panel.

## Implication for the next gate

Several exact answers survived on the donor side for cases where the graft produced no correct grids. The immediate bottleneck candidate is the interface between the donor trajectory and Qwen's output process. Before adding learned routing, test whether the projected prompt-only states expose the donor's answer-relevant information. Fit a shared readout on fitting families and evaluate on held-out families, comparing pretrained versus randomized states, query-only versus demonstration-conditioned states, and matching versus shuffled puzzle states. Measure whether a richer interface preserving per-cell state yields paired exact-grid gains over direct LoRA and distillation. Keep the public ARC-AGI-2 exposure panel as a reproduction check and reserve the primary gate for a clean split. Cross-domain abstraction and sequential acquisition remain future endpoints.

## Reproduction

Acquire the pinned [Iteration 3 assets](../../configs/iteration3_assets.json) and [Glass external assets](../../configs/glass_external_assets.json). The trained donor replay and feature extraction use the existing Transformers environment and the official ARC release code. The LRT read-only KV cache has a local compatibility shim for the installed Transformers version.

```sh
ARC_PYTHON=runs/emergence/theta-env/bin/python
.venv/bin/python -m atlas.glass.arc_graft_data
$ARC_PYTHON -m atlas.glass.external_assets latent-recurrent-thoughts qwen3-0.6b
$ARC_PYTHON -m atlas.glass.arc_graft_donor --identity-only --cap 192
$ARC_PYTHON -m atlas.glass.arc_graft_donor --pilot --resume --cap 112 --views 2
$ARC_PYTHON -m atlas.glass.arc_graft_donor --pilot --head-adapt --cap 112
$ARC_PYTHON -m atlas.glass.arc_graft --pilot --fit-cache --steps 8 \
  --arms frozen graft random-core lrt-scratch lora aligned-graft tool trace-distill
$ARC_PYTHON -m atlas.glass.arc_graft --pilot --fit-cache --steps 8 --live-check
$ARC_PYTHON -m atlas.glass.arc_graft --pilot --fit-cache --steps 8 --extend-cap 160
$ARC_PYTHON -m atlas.glass.arc_graft --pilot --fit-cache --steps 8 \
  --float32 --arms lora distill trace-distill
$ARC_PYTHON -m atlas.glass.arc_graft --pilot --fit-cache --steps 8 --float32 --extend-cap 160
```

The preserved 32-query identity replay was run first with a 192-token cap and the upstream non-speculative decoder. The compact continuation uses the upstream greedy-verified speculative decode. Split manifest (`runs/glass/arc-graft-splits.json`) · Donor predictions (`runs/glass/arc-graft-donor.json`) · Donor adaptation diagnostic (`runs/glass/arc-graft-donor-head-adapt.json`) · bfloat16 recipient ledger (`runs/glass/arc-graft-recipient-pilot.json`) · float32 recipient ledger (`runs/glass/arc-graft-recipient-pilot-float32.json`) · bfloat16 cap replay (`runs/glass/arc-graft-extended-pilot.json`) · float32 cap replay (`runs/glass/arc-graft-extended-pilot-float32.json`) · Live check (`runs/glass/arc-graft-live.json`)
