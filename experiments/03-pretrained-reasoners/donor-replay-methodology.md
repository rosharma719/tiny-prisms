# Released donor replay methodology

The [donor replay report](donor-replay.md) gives the measured settings, outputs, and throughput. The [asset lock](../../configs/iteration3_assets.json) records checkpoint revisions, release hashes, licenses, and source commits.

## Native checkpoint evaluation

The public smoke cohort came from shared donor provenance and was ordered by total demonstration input and output cells plus query input cells, with task ID as the tiebreaker. Query outputs were reserved for scoring. Each attempt used deterministic decoding, one identity view, and no test-time weight updates. The solver was scored by exact complete-grid match, and a task passed only when all queries were correct. The report gives loop count, cap, invalid or truncated generations, and timing for each measured condition. The public cohort served as a replay check because the archive audit found public evaluation exposure.

The local TRM runner reused the released architecture and grid encoding with the upstream mean-embedding fallback. The competition preprocessing recipe uses `dataset.build_arc_dataset --subsets training2 evaluation2 concept --test-set-name evaluation2`. The local mdlARC runner reused the native dataset and cached greedy decoder. Its upstream configuration uses `eval_only: true` and `enable_finetune: false` for a frozen replay. [TRM verification recipe](https://huggingface.co/arcprize/trm_arc_prize_verification) · [mdlARC release](https://github.com/mvakde/mdlARC/releases/tag/v3.1-nov2026) · [mdlARC evaluation configuration](https://github.com/mvakde/mdlARC/blob/79fc7bbd8fb7cc109cc9326cb5601b436a94cc75/specs/README.md)

The separate feasibility checks compared Theta-200M reconstruction with distortion-matched noise and low-rank SVD, and measured whether SmolLM2 adapter variants could fit a fixed ARC example. Their purpose was to verify implementation and establish the scale of perturbations and trainable parameters.

## Confirmation decision

The subsequent [SmolLM2 pilot](smollm2-transfer.md) used a small integration panel. Its intended confirmation criteria were a five-point gain over matched direct learning on family-macro accuracy across demonstration counts, a positive paired family-and-seed bootstrap interval, and gains in both of at least two distinct domains. The proposed holdout contained at least eight untouched families and three adaptation seeds, with complete known ancestry separated from donor and recipient fitting. The pilot stayed at the generation floor and did not advance to that comparison.
