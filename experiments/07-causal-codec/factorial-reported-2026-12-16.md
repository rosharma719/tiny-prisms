# Multi-seed factorial: reported interim results, 2026-12-16

Source: researcher-supplied chat update; not independently audited against run files. Three teacher networks × three recipient seeds = nine runs per reported cell, 1,000 training updates each. b = decisions, bt = decisions + natural trajectory, bc = decisions + causal supervision, btc = combined. See [protocol](factorial-protocol.md) for objective definitions: btc also includes edited-state supervision, so contrasts are supervision packages rather than a perfectly isolated natural-trajectory × edited-decision factorial. All arms have teacher input/output interfaces; trajectory states are weight-aligned, not architecture-independent.

| Teacher | Arm | Exact | Exact 32 nodes | Held-out edit agreement | Reported spread |
|---|---|---:|---:|---:|---:|
| Bellman-Ford | b | .42 | .05 | .13 | .10 |
| Bellman-Ford | bc | .57 | .16 | .16 | .08 |
| Bellman-Ford | bt | .55 | .16 | .43 | .17 |
| Bellman-Ford | btc | .64 | .26 | .64 | .12 |
| DFS | b | .03 | 0 | .15 | — |
| DFS | bc | .08 | 0 | .17 | — |
| DFS | bt | .10 | 0 | .26 | — |
| DFS | btc | .24 | 0 | .32 | — |
| mst_kruskal | b | .98 | .67 | .50 | .11 |
| mst_kruskal | bt | .98 | .69 | .59 | — |
| mst_kruskal | btc | .98 | .69 | .62 | .11 |

Spread type not specified; do not interpret as confidence intervals. Kruskal bc and mst_prim cells not supplied. Exact and edits are teacher agreement; not necessarily ground-truth correctness. Bellman-Ford contrasts bt-b +.30, bc-b +.03, btc-bc +.48, btc-bt +.21, package interaction +.18. These are descriptive differences, not significance tests. The initial one-teacher pilot (b/bt/btc edits .11/.62/.75) was optimistic. Kruskal ordinary exact is at ceiling despite differing edit fidelity. DFS 32-node teacher is unqualified at fixed L8; low agreement is not evidence of successful algorithm reconstruction nor attributable solely to teacher failure.

Causal arms reportedly consume ~1.8× the graph-loop compute. One provisional compute-matched Bellman-Ford bt result .55 vs btc aggregate .64 is not a paired replicated contrast. Remaining matched runs and mst_prim were still running at report time; no claim of completion. Researcher reported extension of pod stop to 03:00Z, then early shutdown after copying; live status not verified.

Extraction reported for qualified Bellman-Ford/BFS/Dijkstra teachers (three seeds each): 512 support graphs, 128 disjoint queries; outputs and early-stop logits, trajectories, four finite-difference directions at loops 1/2/4/8 at two scales, ten controlled continuations, hop distance, weighted distance, shortest-path count and reachability targets. Extraction script committed in atlas/codec/extract.py; raw files not supplied to this writer. Use graph-level splits; predecessor-derived controls; count scalar observations, teacher forward calls and actual compute; qualify teachers by horizon and size. Rotation controls must transform readouts and edits consistently. Test whether the causal fidelity differences predict few-shot acquisition on targets absent from the native readout, controlling for ordinary fidelity. Do not assume they do.

Prior accumulation and teacher qualification are already in [README](README.md). Adaptive context reported results and proposed larger run: [research record](../08-observability-reproduction/reported-adaptive-context-2026-12-16.md).
