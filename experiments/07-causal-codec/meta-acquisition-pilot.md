# Acquisition-first pilot and path-count audit (2026-12-16)

## Reported real-bank results

The researcher reports 9 census teachers × 3 recipient seeds × 4 evidence budgets, approximately 2,800 rows in runs/codec/acquisition-bank.json, not available to this writer. Hop distance: plain outputs .018 vs hidden .011; weighted distance and reachability zero error from 16 graphs. Path count NMSE (4/16/64/128 graphs):

| Evidence | BFS | Bellman-Ford |
|---|---|---|
| predecessor | .082/.089/.081/.078 | .109/.102/.094/.095 |
| early logits (8) | .078/.039/.032/.026 | .103/.100/.091/.088 |
| hidden | .095/.103/.068/.023 | .104/.101/.090/.085 |
| shuffled hidden | .097/.087/.082/.078 | .107/.103/.096/.096 |
| finite differences | .090/.083/.073/.070 | approximately outputs |
| continuations | .083/.080/.075/.069 | approximately outputs |

Dijkstra reported similar to Bellman-Ford; no exact cells supplied. Real data results are researcher-reported, not independently reproduced here. Fine-tuning acquisition still running as of report.

## Critical missing baseline

A predecessor tree alone does not specify path multiplicities, but the tree's correct BFS distances plus original graph adjacency do: c(source)=1; c(v)=sum c(u) over incoming edges with d(u)+1=d(v). Therefore compare the deterministic zero-label recurrence using predicted predecessor distances. Also audit recurrence using ground-truth hop distances as a target-definition check, never as an input feature. If this solves the task, early logits may simply improve linear decodability, not reveal inaccessible information. The exact algorithm from graph inputs is also a valid oracle, but is not a matched-compute learned baseline.

## New code

`atlas/codec/meta_acquire.py` implements a small acquisition-trained feature map through differentiable ridge, with source teacher families and target types held out. Use final/early/hidden/both modes. All modes include the stronger predicted-predecessor recurrence, raw local graph summaries and final logits. Hidden features are temporal within-node Gram matrices, invariant to a common orthogonal channel change (not arbitrary layerwise transforms or semantic alignment). Training episodes split source support graphs into support and meta-query. Objective is meta-query NMSE, not reconstruction. Test uses held family/target, nested support, support-only grouped ridge selection, locked query graphs. Compare linear, identical untrained random feature map and trained map. Same-target source training is optional and must be labelled as non-novel target transfer. Source labels, raw teacher inference and pretraining compute are extra resources, not matched total evidence. These are frozen readouts, not autonomous executors. Only 3 non-held target types, mostly already recoverable from output; this is a diagnostic, not a foundation-model pretraining corpus. No automatic scaling, no effect on existing jobs.

```bash
# First, CPU audit. Inspect audit[].count_audit.support and query.
python -m atlas.codec.meta_acquire runs/codec/evidence/*.npz --audit-only --out runs/codec/path-count-audit.json
# Only if support recurrence does not already solve the chosen target:
python -m atlas.codec.meta_acquire runs/codec/evidence/*.npz --out runs/codec/meta-early-bfs.json --holdout-family bfs --holdout-target lognsp --mode early --steps 300 --device cuda
```

The train command stops before optimization if all held-family support predecessor recurrence NMSEs are below .001. Query metrics are reported as audit, not used for this gate or tuning. Compare mode final/early/hidden/both using distinct output files, matched seed and steps; repeat seeds and held families. No need to spend GPU time on a solved task. Do not force except for smoke tests or deliberately labelled diagnostics. Stronger task design must distinguish graph-algorithm computation from decoding and evaluate actual acquisition/compute benefits. Use external heterogeneous reasoners and nontrivial held target tasks before scaling.

## Validation

Executed CPU-local implementation checks: diamond recurrence; hidden Gram rotation invariance; finite gradient through differentiable ridge; synthetic two-family extractor-compatible NPZ end-to-end, both fail-fast support gate and forced three-update training with held-family evaluation. Tests used CPU PyTorch 2.10.0 and NumPy 2.3.5. The real banks and CUDA are unavailable in this environment. The script is not a tested CUDA production job. It retains compact feature matrices for all loaded banks on chosen device; memory/time profiling needed on GPU. No target performance on actual data is claimed.


## Real-data audit decision (reported, 2026-12-16)

All three BFS teachers: predicted predecessor distances + input adjacency yield zero log path-count NMSE under the exact recurrence. The proposed held-BFS meta pilot therefore fails its information gate and was not launched. Earlier lower-error early-logit readout indicates easier decoding for the restricted linear learner, not extra information beyond ordinary outputs and inputs. It could still have computational value if it beats a direct recurrence on actual resource costs; no such measurement exists. Bellman-Ford and Dijkstra predecessor hops reportedly only ~73% exact, and their evidence banks contain nearly identical task/input behavior, so a split by algorithm label alone is not a clean independent computation split. Neither yields >~10% observed privileged readout gain. No clean nontrivial held-out target in the current nine banks. Do not force this training job. Actual audit JSON not supplied here; conclusions are researcher-reported.

## Replacement benchmark decision (proposed, not run)

1. Separate a decoding track (recover task-relevant information from existing outputs) from an acquisition track (execute an unseen target computation on fresh inputs without the target teacher). A deterministic task's output is mathematically determined by its input; the meaningful question is resource-efficient identification/execution, not information absent from the raw input.
2. Qualify the target computation itself and rule out duplicate algorithms/lineages using behavior on discriminating cases, not just names. Lock entire target algorithms and independent checkpoints. For graph tasks include directed/weighted/negative-edge cases only where teacher qualification and task definitions support them; do not assume Bellman-Ford and Dijkstra differ on nonnegative shortest-path instances. Candidate targets: hop-constrained weighted distances, weighted shortest-path multiplicity with appropriate positive-weight conditions, and distinct reachability/ordering/connectivity problems. Use reference implementations and preregister target distributions; do not claim these targets are hard until measured. Compare direct algorithms (accuracy and actual compute) as well as learned input-only baselines. Avoid leakage from target labels into source features, task selection or query evaluation.
3. For public checkpoint acquisition, hold out entire independently trained lineages and architecture/task groups where possible. Use independent executable target blocks or operators with full native interface, fixed natural-input calibration and disjoint query documents. First fit an abundant-data context oracle; then compare target-only fit, source-pretrained context acquisition, matched conventional transfer, native quantization and independent distillation. Privileged modalities are optional acquisition evidence, not the objective. Count source training, target evidence/teacher calls, retained bytes and adaptation/execution cost separately. Start small and benchmark on CPU if feasible; GPU scaling requires an oracle pass and a material acquisition advantage under a prespecified budget. This does not authorize an active GPU launch.
4. Retain causal reconstruction as a separate evaluated capability; the completed core fine-tuning data do not support treating it as a predictor of acquisition. A new context-based reuse experiment must evaluate it directly (see factorial report).
