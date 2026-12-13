# mdlARC to pretrained SmolLM2

The first transfer pilot used the released mdlARC donor and SmolLM2-135M. The primary comparison is alignment to trained recurrent states versus direct ground-truth LoRA. The protocol includes a random-donor control and evaluates the recipient independently of the donor. [Transfer protocol](smollm2-methodology.md)

## Provenance and screening

ARC-Mini supplies independent source IDs and labeled generator seeds. The initial audit screened 30 families of ten queries each. It excluded one family, whose pair matched a ConceptARC Center demonstration in TRM’s source after geometry and palette normalization. Both additional candidates passed. The frozen analysis cohort takes the first passing replacement, for **30 families and 300 queries**. The audit scanned 1,066,948 solved pairs per pass for exact correspondence and tested 10,407 original-source pairs under geometry and palette transformations. The audit covers known sources, documented ancestry, and instance overlap. Semantic rule equivalence and undocumented exposure remain unresolved. [Frozen generator and seed lock](../../configs/iteration3_arc_mini_lock.json) · [ARC-Mini generator source](https://github.com/Omega-Reasoning/ARC-Task-Generators-Inventory)

A validation run caught extra start tokens in the initial batched serializer. The corrected implementation uses the native context encoder. It matched the frozen greedy correctness pattern on a three-query calibration fixture. The earlier donor cache, scores, and adapter were excluded and rerun with the corrected targets.

## The donor on generated tasks

At six loops, frozen mdlARC produced the exact answer token sequence on **207/300 ARC-Mini queries (69.0%)**. The family-bootstrap 95% interval was 55.3–81.7%. Sixteen families scored 10/10, and four scored 0/10. This is the teacher-forced all-token exact metric, with a greedy calibration check on the public fixture. It uses authored elementary ARC-Mini rules and a context-size screen. The result establishes competence on the screened generated inputs. The semantic novelty qualification, more elaborate compositions, and per-rule causal interpretation remain open.

| Loops | Exact on the same 60-query subset | Mean answer NLL |
| ---: | ---: | ---: |
| 1 | 39/60 | 0.0456 |
| 3 | 43/60 | 0.0600 |
| 6 | 41/60 | 0.0780 |

From one to three loops, nine queries became correct and five became incorrect. Increasing depth to six then corrected two queries and broke four. Recurrence helped some queries and hurt others. The 300-query sweep took 402 seconds on MPS and about 12 CPU core-seconds of orchestration. The 60-query sweep across all three depths took 141 seconds.

On six familiar RE-ARC families, the donor benefited more consistently from recurrence. Each column contains 18 verifier-checked queries. The alternate-demo column uses fresh demonstrations for the exact same 18 queries. The harder-generator column keeps the original demonstrations and uses queries with a median of 150 input cells, compared with 30 for the fresh queries.

| Loops | Fresh queries | Alternate demonstrations | Harder, larger queries |
| ---: | ---: | ---: | ---: |
| 1 | 1/18 | 2/18 | 0/18 |
| 3 | 4/18 | 9/18 | 1/18 |
| 6 | 7/18 | 10/18 | 4/18 |

## What the recurrent states captured

In the eight-family probe, a nearest-centroid classifier identified all 16 held-out instances from recurrent states, including after horizontal reflection and color permutation. This held from loop one through loop six. Cosine agreement between paired surface variants fell from 0.995 to 0.980 over those loops, against 0.954 to 0.927 for a shuffled pairing. The probe can read family identity, which may include layout and object cues.

Across five counterfactual cases, swapping the demonstrated output colors increased the mean log odds of the edited answer at the first divergent token by 16.82 nats. Editing only the last demonstration increased the same log odds by 8.61 nats. Patching the edited query-boundary state into the original at loop two changed the log odds by −0.005 nats on average. Norm-matched noise changed them by −0.001, and the identity patch was exact. The demonstrations moved the model toward the edited rule. The single-position patch supplied no evidence that this state alone carries the inferred rule.

## First donor-enhanced recipient

The T4 adapter, saved under `runs/iteration3/transfer/smollm2-seed41803/T4/`, was trained on the 48 ARC episodes and deployed independently of mdlARC. The matched LoRA methods each used 12 optimization steps over 6,784 tokens and deployed 115,200 parameters. T4 and T5 each added 27,696 training-only alignment parameters. T1 adapted 18,432 active embedding parameters. Training took roughly 20–22 seconds per adapter on CPU, excluding evaluation and the shared donor cache.

| Condition | Exact answers | RE-ARC NLL | MLC NLL | CPU fit wall time |
| --- | ---: | ---: | ---: | ---: |
| T0 | 0/43 | 0.8413 | 2.1569 | — |
| T1 | 0/43 | 0.7608 | 1.5008 | 20.0 s |
| T2 | 0/43 | 0.7592 | 1.7012 | 21.3 s |
| T3 | 0/43 | 0.7644 | 1.7140 | 21.2 s |
| T4 | 0/43 | 0.7573 | 1.6971 | 22.4 s |
| T5 | 0/43 | 0.7575 | 1.6958 | 21.2 s |

All six conditions scored **0/43 exact** across the evidence curves. The suite contains one query per RE-ARC family at 1, 2, 4, 8 and 16 demonstrations for seven families, plus two MLC queries at up to eight demonstrations from one grammar. Grids use compact digit rows to limit context cost. T4’s mean negative log likelihood was 0.0019 nats per token lower than direct LoRA on RE-ARC and 0.0042 lower on MLC. The random donor showed a similar likelihood change. T4 was 0.0002 nats per token below T5 on RE-ARC and 0.0013 above T5 on MLC. The exact endpoint is at the floor, and the MLC check covers one grammar. Qwen confirmation remains gated.

Reloading the saved adapters with no donor reproduced their held-out likelihoods on the two greedy calibration prompts. None of T0, T2, T4 or T5 solved those prompts under shared 40-token budgets. On 24 new queries from the familiar adaptation families, T2, T3, T4 and T5 each solved 1/24, T1 solved 2/24, and T0 solved 0/24. T4 and T2 emitted the correct terminator under teacher forcing on 21/24, indicating that the low exact accuracy also reflects wrong grid content. WikiText-2 sample perplexity ranged from 36.08 to 36.16 over 1,024 tokens, with frozen SmolLM2 at 36.14.

## Theta perturbation and latent refinement

The original solved 9/16 in this separate ARC-Mini slice. The sweep used fixed Frobenius-matched noise and the released Theta reconstruction residual for each of two mdlARC tensors.

| Tensor | Exact at 1× Theta / noise | Exact at 4× Theta / noise | Mean NLL at 4× Theta / noise |
| --- | ---: | ---: | ---: |
| Recurrent target/demo gate | 9/16, 9/16 | 8/16, 9/16 | 0.1564, 0.1664 |
| Output head | 11/16, 9/16 | 8/16, 7/16 | 0.2855, 0.1695 |

At 4× on the gate, the average loop-six state moved 12.0% in relative norm under Theta and 12.7% under matched noise. The output-head perturbation left the recurrent states intact. At 1× and 0.5×, the Theta output head gained two exact answers while increasing mean NLL compared with the original.

A five-candidate search used the released Theta decoder and chose latents by either weight error or functional loss on eight disjoint calibration families. The functional choice solved 10/16 on evaluation, compared with 11/16 for both the initial latent and the weight-error choice. This is a selected-tensor and local-search result. It leaves full-block reconstruction and Theta as an adaptation prior open.

## Reproduction

The runs used MPS for the donor and CPU for the recipient. Serializing the MPS analyses improved throughput on the 16 GiB laptop.

```sh
runtime=runs/iteration3/venv/bin/python
uv venv --python 3.13 runs/iteration3/venv
python3 -m atlas.iteration3.assets
uv pip install --python "$runtime" -r configs/iteration3-requirements.txt
PYTHONHASHSEED=0 "$runtime" -m atlas.iteration3.transfer_data --from-lock configs/iteration3_arc_mini_lock.json
"$runtime" -m atlas.iteration3.donor_transfer validate
"$runtime" -m atlas.iteration3.donor_transfer targets
"$runtime" -m atlas.iteration3.recipient --device cpu --conditions T4 T2 T5 T3 T1 T0
"$runtime" -m atlas.iteration3.recipient_check --device cpu
python3 -m atlas.iteration3.transfer_summary
"$runtime" -m atlas.iteration3.donor_transfer benchmark --source arc-mini-screened.json --depths 6
"$runtime" -m atlas.iteration3.donor_transfer benchmark --source arc-mini-recurrence.json --depths 1 3 6
PYTHONHASHSEED=0 "$runtime" -m atlas.iteration3.familiar
"$runtime" -m atlas.iteration3.donor_transfer benchmark --source familiar.json --depths 1 3 6
"$runtime" -m atlas.iteration3.mechanisms
"$runtime" -m atlas.iteration3.reconstruct prepare-lape
"$runtime" -m atlas.iteration3.theta_sensitivity
```

To repeat candidate screening, run `transfer_data` without a lock, then `transfer_data --families 32 --extend`. Run `family_audit`, `family_audit --extra`, and `family_audit --lock` before scoring a new screened cohort.

The transfer files are under `runs/iteration3/transfer/`. Values measured on the public fixture or screened generator cohort are exploratory. No cloud accelerator allocation was used.
