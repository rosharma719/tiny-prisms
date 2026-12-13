# ARC-to-language graft — Evaluation protocol

**Status:** The local [interface pilot](pilot.md) and [representation audit](representation-audit.md) are complete. The held-out ARC-AGI-2 capability comparison remains open.

## Question

Can a pretrained language model solve unfamiliar ARC tasks by reading the internal trajectory of an independently trained ARC specialist? The primary endpoint is exact full-grid accuracy. A separate experiment would test whether any gain transfers to language-native reasoning without rendering the questions as grids.

## Integration milestones

1. Delegate through the specialist's textual answer. The first pilot implemented this control.
2. Give the recipient access to frozen specialist states. The first pilot verified the wiring.
3. Recover and use structured specialist state. The representation audit compares recoverability before projection and exact generation after projection. The [native decoding audit](native-decoding-audit.md) checks the original readout and establishes a scheduled donor-side continuation interface.
4. Give the recipient access to the specialist's evolving native state at fixed output steps. Compare static, dynamic, and different-puzzle states at equal donor compute.
5. Supply recipient-generated representations to the specialist and test repeated recipient-controlled invocation while measuring native competence.
6. Test reuse on language-native abstraction with a separately defined verifier and no grid-conversion requirement.

## Models and comparisons

The pilot paired the released 99.8M-parameter Looped mdlARC checkpoint with Qwen3-0.6B. Both models remained frozen in the graft arm. A learned projection mapped four prompt-only recurrent states into the Latent Recurrent Thoughts continuous-prefix interface. The donor receives the puzzle demonstrations and query input. The recipient generates its own grid. [mdlARC release](https://github.com/mvakde/mdlARC/releases/tag/v3.1-nov2026) · [Qwen3 checkpoint](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca) · [LRT implementation](https://github.com/czl-david/latent-recurrent-thoughts/tree/1113bfbb12de8a9d4703f98a37eef2ffcc566a7c)

| Comparison | Purpose |
| --- | --- |
| Frozen Qwen | Measure baseline generation and retention |
| Native mdlARC and Qwen given its proposed grid | Measure direct solver accuracy and what textual delegation delivers |
| Direct LoRA, answer distillation, and trace distillation | Measure conventional acquisition on matched fitting cases and recipient update budgets |
| Randomized recurrent core and newly trained LRT module | Control for a frozen architecture with the same interface and for learning a new recurrent module |
| Pretrained graft, with and without matched-view initialization | Measure the contribution of the pretrained recurrent state and the effect of alignment |

The [native decoding audit](native-decoding-audit.md) separates grid-color generation from syntax and shape prediction. For dynamic graft comparisons, freeze the output contract before fitting. When using supplied dimensions, report them as an oracle condition. An autonomous ARC result requires the recipient's own grid dimensions. Match donor prefill and token steps across the static, dynamic, and shuffled controls, with a learned constant prefix to measure generic soft prompting.

The most direct comparison isolates the weights of the recurrent core by sharing its architecture, input, and interface with the randomized arm. The pilot matched target examples and update counts across fitted conditions. A confirmatory run would also measure calibration, donor preprocessing, recipient fitting, and live inference costs separately, including which costs are amortized.

## Data and scoring

- **Public replay.** The archive audit found all 120 official public evaluation families and all 167 public query-answer pairs in original puzzle payloads. These items test native replay. The released 37.08% Kaggle submission used hidden tasks, test-time fine-tuning, a larger view budget, and four L4 GPUs. [Archive audit](../03-pretrained-reasoners/donor-replay.md) · [Competition notebook](https://github.com/mvakde/mdlARC/blob/79fc7bbd8fb7cc109cc9326cb5601b436a94cc75/kaggle_submissions/notebooks/submit_d1024_e440_ddp4_ft180.ipynb)
- **Screened diagnostic.** The local ARC-Mini cases were screened against known family IDs, archived instances, and RE-ARC verifiers. Undocumented provenance and broader semantic overlap remain unresolved. [Overlap audit](../03-pretrained-reasoners/recipient-and-recurrence.md#executable-overlap-audit) · [ARC-TGI](https://arxiv.org/abs/2603.05099)
- **Confirmatory split.** A defensible split needs private or independently authored ARC-AGI-2 families with documented generator ancestry and no known overlap with fitting data or the donor corpus. Lock the family list before interface fitting or model selection. Report exact complete grids, all-query task accuracy, invalid and capped outputs, and paired contrasts by family. The target is at least a 10-percentage-point gain over the frozen recipient, followed by a comparison with the conventional baselines under matched budgets. [ARC-AGI-2](https://github.com/arcprize/ARC-AGI-2) · [ARC-GEN](https://github.com/google/ARC-GEN)

The pilot's short WikiText likelihood check measures the ordinary language route. A broader retention test would also measure everyday language behavior. Separate follow-ups would test zero-shot language-native abstraction or mathematical induction and then the cost of learning a distinct capability in a sealed sequential task stream. [Continual-ARC](https://continual-arc.unify.ai/)
