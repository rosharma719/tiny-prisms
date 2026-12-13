# Recipient qualification and mdlARC dynamics

This sprint separates recipient memorization, output formatting, answer recognition, and generalization. It also probes how a released mdlARC checkpoint responds to changes in its demonstrations. [Protocol and gates](ITERATION_3_DYNAMICS_PLAN.md)

## Recipient diagnosis

Rank-four ground-truth LoRA reached **31/32 exact on the fitting set** after eight passes, 64 updates and 35,488 processed tokens. Mean fitting-answer NLL fell from 1.101 to 0.010 nats per token. The adapter produced the right grid on all eight fitting-set greedy checks. The previous pilot used a smaller adapter and fewer updates. This diagnostic changes both factors.

| Held-out check | Frozen exact | Adapted exact | Frozen answer NLL | Adapted answer NLL |
| --- | ---: | ---: | ---: | ---: |
| Familiar-family query, gold-prefix scoring | 0/16 | 3/16 | 1.040 | 1.447 |
| Source-screened ARC-Mini query, gold-prefix scoring | 0/12 | 4/12 | 0.436 | 0.607 |
| Released MLC grammar, gold-prefix scoring | 0/8 | 0/8 | 2.157 | 2.373 |
| Familiar-family recognition, four choices | 6/16 | 10/16 | — | — |
| Source-screened ARC-Mini recognition, four choices | 7/12 | 7/12 | — | — |

Greedy format validity improved from 1/8 to 8/8 on the familiar subset, and from 3/8 to 6/8 on the ARC-Mini subset. Exact greedy accuracy reached 2/8 and 3/8 respectively. Three of the four exact ARC-Mini answers came from the nine recipient families without an executable verifier match in the audit below. Thus stronger direct adaptation taught formatting and memorization, with a small exact-answer gain. It also increased held-out mean NLL. The familiar-family result fell short of the six-answer qualification threshold, and recognition improved only on familiar families. This leaves the counterfactual transfer, Theta optimization comparison, and Qwen training gates closed.

Frozen Qwen2.5-0.5B ranked the gold choice first on 1/4 familiar queries and 3/4 ARC-Mini queries. Its canonical-token exact score was 0/12 including MLC. One of its two ARC-Mini greedy outputs parsed to an exact grid. Parsed-grid and canonical-token scores differ when a valid output uses alternative token boundaries or whitespace. The check used a small fixed subset and FP16 inference on MPS. [Released Qwen checkpoint](https://huggingface.co/Qwen/Qwen2.5-0.5B)

## Executable overlap audit

Of 30 source-screened ARC-Mini families, **10 agreed on every tested pair with at least one RE-ARC verifier from a known donor source**, sometimes after a rotation or reflection. mdlARC solved **94/100** queries in those families and **113/200** in the remaining 20. The previous pooled score was 207/300.

The audit ran 391 donor-source verifiers across eight orientations per family. A match means agreement on the generated pairs, including demonstrations and queries. Different implementations can agree on this support, and unsupported inputs and timeouts leave some comparisons unresolved. The result identifies substantial functional overlap among families that passed ID and instance screening. The remaining score describes the subset without a detected RE-ARC match. ARC-AGI-2 rule equivalence and color-conjugate equivalence are still open.

## Whole-trajectory interventions

In 10 color-rule edits, fully edited demonstrations shifted mean log odds at the first differing answer token by **14.96 nats** toward the edited color. Editing only the first or last demonstration shifted the endpoint by 8.81 or 9.15 nats. The answer prefixes agree through the intervention point. Changing unread answer tokens or copying the original states back produced zero drift on that fixture.

| Position group | Loops 1–2 patch / noise | Loops 5–6 patch / noise | All loops patch / noise |
| --- | ---: | ---: | ---: |
| Demonstrations | +0.82 / −0.05 | +3.54 / +0.06 | +4.22 / +0.55 |
| Query | −0.15 / −0.05 | +2.55 / +0.31 | +2.45 / +0.61 |
| Both | +0.56 / +0.07 | +4.95 / +0.67 | +4.93 / +0.60 |

The numbers are changes in log odds in nats, averaged across 10 cases. All nine position/window comparisons use a per-token norm-matched noise control. The late joint patch exceeded noise in 9/10 cases and reversed the preferred color in 1/10. Consistently editing all demonstrations reversed it in 6/10. The intervention replaces all selected token states across the selected loops and can carry low-level color evidence.

At loop six, the query-state averages had mean cosine similarity 0.998 under recoloring, 0.968 for an independent draw of the same generator, 0.977 for an output-rule edit with the original inputs, and 0.752 across different generators. The high similarity on the output-rule edit shows that raw pooled cosine has limited specificity for the rule. Same-generator episodes can also share layouts and object statistics.

An exploratory follow-up tested a smaller intervention at loops five and six, chosen after the late-window effect appeared. It pooled the edit direction separately over demo and query tokens and transferred it from an independent scene after matching the active edit colors. Across ten scene pairs, the direction moved log odds by +0.45 nats on average and exceeded noise in 8/10. The same-scene pooled direction moved them by +0.58 and matched noise by −0.12. None of these pooled interventions reversed the preferred color. This leaves identification of an abstract, causally reusable rule representation open.

## Reproduction

From the repository root, use the Python environment in the [laptop sprint](ITERATION_3_SPRINT.md). The following commands reuse the locked ARC-Mini generator sources and adaptation episodes. The Qwen checkpoint has a pinned revision and checksum in the asset lock.

```sh
runtime=runs/iteration3/venv/bin/python
python3 -m atlas.iteration3.assets
PYTHONHASHSEED=0 "$runtime" -m atlas.iteration3.transfer_data --from-lock configs/iteration3_arc_mini_lock.json
"$runtime" -m atlas.iteration3.recipient_diagnosis --device cpu
"$runtime" -m atlas.iteration3.recipient_diagnosis --model qwen-calibration --device mps
"$runtime" -m atlas.iteration3.trajectory
"$runtime" -m atlas.iteration3.cross_trajectory
PYTHONHASHSEED=0 "$runtime" -m atlas.iteration3.rule_overlap
.venv/bin/python -m pytest -q
```

Detailed predictions, the fitting curve, patch data, verifier matches, and the diagnostic LoRA checkpoint are under `runs/iteration3/transfer/`.
