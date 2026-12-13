# Released mdlARC to pretrained SmolLM2

The laptop sprint established working checkpoints, recurrent hooks, and adapter interfaces. This pilot tests whether intermediate states from the released mdlARC donor improve a pretrained SmolLM2 recipient’s subsequent in-context learning. TRM is deferred until its intended puzzle identity and inference procedure can be reproduced. Qwen remains conditional on reproducible transfer. [Laptop sprint](ITERATION_3_SPRINT.md)

## Conditions and budgets

| Work | Protocol | Ceiling |
| --- | --- | ---: |
| Provenance | Audit ARC-Mini generator roots, known donor parents and composition ancestry, and grid-pair overlap against the released training sources | 2 core-hours |
| Frozen donor | ARC-Mini candidates with ten queries per generator, with families as the independent units. Check 1, 3 and 6 loops. Use RE-ARC for familiar sources and separate diagnostics for alternate demos and higher upstream generator difficulty | 4 core-hours |
| Mechanisms | Probe recurrent states across released generator families, surface transformations, and consistent and conflicting edited demonstrations. Use identity and norm-matched interventions | 4 core-hours |
| Theta | Compare released decoder residuals and matched noise at 0.25×, 0.5×, 1×, 2× and 4×. Fit latent candidates on disjoint calibration families | 2 core-hours |
| SmolLM2 | One inexpensive integration seed initially. T4 versus T2 is the primary contrast | 6 local compute-hours |
| Qwen | Reconfirm on 0.5B base only after the family audit, recipient pilot and replication gates | Conditional GPU |

Evaluate exact output and all-token likelihood at fixed evidence and recurrence. Inspect per-family variation and use family-level resampling. The screening cohort uses independent ARC-Mini generator source IDs and generated seeds. An automated overlap pass establishes source and instance provenance. Human rule-equivalence review remains a separate qualification. Novel abstract combinations and CURI, ACRE and Reasoning Gym stay reserved for confirmation. [ARC-TGI](https://github.com/Omega-Reasoning/ARC-Task-Generators-Inventory) · [RE-ARC](https://github.com/michaelhodel/re-arc)

## Recipient protocol

| Condition | Additional supervision |
| --- | --- |
| T0 | Frozen recipient |
| T1 | Ground truth, sparse input embedding deltas |
| T2 | Ground truth, common rank-two attention LoRA |
| T3 | T2 plus the released donor’s soft color distributions at every aligned output cell |
| T4 | T2 plus alignment at the query boundary to released mdlARC states from loops 2, 4, and 6 |
| T5 | T4 with a randomly initialized, architecture-matched donor |

Use 48 episodes covering 24 ARC-AGI-2 training families. Align color cells in T3 on the same reference-prefix contexts. For T4 and T5, fit a train-only PCA to each selected donor loop and regress the 48 standardized coordinates from the recipient prompt boundary. Use one pass over the adaptation set with 12 four-example updates, the same trainable LoRA layers, optimizer, and data order for T2–T5. T4 and T5 use equal-size training-only alignment heads. Report these heads separately from deployed LoRA parameters. Report T1’s active embedding budget and jointly score sample, update, and cost differences.

The recipient uses only its pretrained weights and saved adapter at evaluation. Score exact answer tokens including an explicit terminator and report answer likelihood as a diagnostic. Run a greedy reload check on a fixed subset with the same generation cap. Provide 1, 2, 4, 8 and 16 demonstrations where the released episode supports them. RE-ARC parent IDs must be absent from recipient adaptation and both known donor lists for the preliminary cross-family recipient diagnostic. MLC supplies a language-format test. None of these domains enter adapter fitting. Check retention on a pinned WikiText-2 sample. [MLC](https://github.com/brendenlake/MLC) · [WikiText](https://huggingface.co/datasets/Salesforce/wikitext)

Evaluate T4 versus T2 on family-macro evidence curves. Report the raw per-shot scores and a paired family bootstrap. A convincing confirmation will also require a trained-donor advantage over T5. Retain Iteration 3’s five-point threshold, positive interval, multi-domain improvement and replication gate before committing Qwen resources. Use the single-seed pilot to establish execution and identify floor effects. [Confirmation gates](ITERATION_3_PLAN.md#confirmation-decision)
