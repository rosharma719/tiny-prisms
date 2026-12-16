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
