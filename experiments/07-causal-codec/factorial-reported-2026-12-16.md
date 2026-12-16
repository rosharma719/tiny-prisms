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
| mst_kruskal | bc | — | — | .55 | — |
| mst_kruskal | bt | .98 | .69 | .59 | — |
| mst_kruskal | btc | .98 | .69 | .62 | .11 |

Spread type not specified; do not interpret as confidence intervals. Kruskal bc edit agreement was subsequently supplied (.55); its exact metrics and mst_prim cells remain unreported. Exact and edits are teacher agreement; not necessarily ground-truth correctness. Bellman-Ford contrasts bt-b +.30, bc-b +.03, btc-bc +.48, btc-bt +.21, package interaction +.18. These are descriptive differences, not significance tests. The initial one-teacher pilot (b/bt/btc edits .11/.62/.75) was optimistic. Kruskal ordinary exact is at ceiling despite differing edit fidelity. DFS 32-node teacher is unqualified at fixed L8; low agreement is not evidence of successful algorithm reconstruction nor attributable solely to teacher failure.

Causal arms reportedly consume ~1.8× the graph-loop compute. One provisional compute-matched Bellman-Ford bt result .55 vs btc aggregate .64 is not a paired replicated contrast. Remaining matched runs and mst_prim were still running at report time; no claim of completion. Researcher reported extension of pod stop to 03:00Z, then early shutdown after copying; live status not verified.

Extraction reported for qualified Bellman-Ford/BFS/Dijkstra teachers (three seeds each): 512 support graphs, 128 disjoint queries; outputs and early-stop logits, trajectories, four finite-difference directions at loops 1/2/4/8 at two scales, ten controlled continuations, hop distance, weighted distance, shortest-path count and reachability targets. Extraction script committed in atlas/codec/extract.py; raw files not supplied to this writer. Use graph-level splits; predecessor-derived controls; count scalar observations, teacher forward calls and actual compute; qualify teachers by horizon and size. Rotation controls must transform readouts and edits consistently. Test whether the causal fidelity differences predict few-shot acquisition on targets absent from the native readout, controlling for ordinary fidelity. Do not assume they do.

Prior accumulation and teacher qualification are already in [README](README.md). Adaptive context reported results and proposed larger run: [research record](../08-observability-reproduction/reported-adaptive-context-2026-12-16.md).


## Subsequent update: paired factorial contrasts and acquisition launch

Researcher-reported paired analysis across nine teacher × recipient-seed units per algorithm. Arms within units share batches and edits. Intervals are reported 95% intervals; the method used to construct them was not supplied. Teacher-state edits start from the teacher's edited state; own-state edits apply the corresponding edit to the recipient's own state.

| Teacher | Effect | Teacher-state edits | Own-state edits |
|---|---|---|---|
| Bellman-Ford | bt − b | +.30 [.19, .41], 9/9 positive | +.21, 7/9 |
| Bellman-Ford | bc − b | +.03 [−.01, .07] | +.12, 7/9 |
| Bellman-Ford | interaction | +.18 [.11, .25], 9/9 | +.23 [.08, .38], 8/9 |
| DFS | bt − b | +.11, 9/9 | +.04 |
| DFS | interaction | +.04 [.02, .07], 8/9 | +.01 (reported as no detectable interaction) |
| mst_kruskal | bt − b | +.09 [.01, .17] | +.20, 9/9 |
| mst_kruskal | bc − b | +.05 (reported nonsignificant) | +.23, 9/9 |
| mst_kruskal | interaction | −.02 (reported as no detectable interaction) | −.18 [−.33, −.04], 1/9 |

Interaction = btc − bt − bc + b. Contrasts refer to packages of supervision, not isolated causal ingredients (see protocol). Three teacher checkpoints per algorithm are the independent teacher-level sampling units; three recipient seeds per checkpoint are nested replicates. The reported intervals may understate uncertainty for generalization across teachers. Report teacher-level means and paired seed contrasts; avoid strong population-wide significance claims with only three teacher clusters. Compute matching remains incomplete.

Interpretation: internal supervision improves measured causal fidelity in these tested settings. Trajectory supervision is more consistently beneficial on teacher-state edits. Bellman-Ford exhibits positive package interaction, including autonomous own-state edits; Kruskal exhibits negative own-state interaction, consistent with partially substitutable supervision (ceiling effects are also possible). Do not claim universal complementarity or recovery of the native algorithm. Distinguish the two intervention protocols.

### Recipient acquisition experiment (launched, no results yet)

Researcher reported 108 factorial recipients, each fine-tuned on three other held-out algorithms, plus scratch and source-native teacher initialization controls; 363 fits total across three shards. All target fits use outputs only, matched evidence/batches/300 updates and recorded learning curves. Script reported as atlas/codec/acquire_recipients.py, not yet committed at this update. Do not infer control replication counts from the total without the manifest. Additional mst_prim and matched-compute recipients conditional on remaining GPU allocation. No live pod status or raw results independently verified.

Interpretation plan:
- Compare paired acquisition curves (area under the curve, steps and wall time to fixed fidelity, endpoint accuracy) within source checkpoint, recipient seed and target algorithm. Include per-target results and scratch/native-source controls.
- Kruskal's near-ceiling aggregate ordinary reconstruction makes it a useful comparison, but does not guarantee identical per-checkpoint behavior or equal representations. Report exact source fidelity, own-state edit fidelity and teacher-state edit fidelity separately; test association with acquisition within source/target, not only pooled across algorithms.
- Separate evidence/compute during target adaptation from the different costs of producing the initial recipients. Include native-source fine-tuning and a matched source training compute comparison. A favorable result would establish a transfer benefit for this supervision/initialization procedure, not yet a compact-context or universal foundation-model result.
- Fine-tuning on a different algorithm tests conventional cross-algorithm transfer. It is distinct from frozen feature reuse for new readouts and from acquisition of a new executable context. Both remain necessary for the broader program.


### Preliminary acquisition update (researcher report, incomplete)

The first approximately 60 runs reportedly showed near-zero correlation between source edit fidelity and target acquisition speed, with similar learning speed across supervision arms. Both acquisition sets reportedly still running, now 573 total planned fits. No full table, manifest, confidence intervals, per-target panels or raw results supplied. Treat this as preliminary, not evidence of equivalence or a definitive null; completion-order selection may matter. Do not use reconstruction as a proxy for acquisition. Report paired within-target contrasts, source-cluster uncertainty, actual source/target compute, and whether confidence bounds exclude practically meaningful acquisition advantages. Preserve the census evidence banks for offline matched-evidence analysis; leave GPU queue unchanged. No live pod status verified.


### Completed core acquisition set (researcher report, 2026-12-16)

363/363 core fits: 324 recipient, 27 native teacher, 12 scratch. AUC of exact-match learning curve during output-only fine-tuning on an unseen algorithm. Higher is better. Reported values (not audited against raw files):

| Source | b | bc | bt | btc | Native | Paired btc minus b (reported interval) |
|---|---:|---:|---:|---:|---:|---|
| Bellman-Ford | .385 | .395 | .381 | .395 | .386 | +.010 [.002,.018] |
| DFS | .418 | .428 | .435 | .447 | .479 | +.029 [.015,.044] |
| mst_kruskal | .101 | .103 | .095 | .098 | .124 | -.004 (no reported detectable effect) |

Reported source causal fidelity versus acquisition correlation within each source between -.03 and +.03 (108 recipient-target fits per source; repeated recipient/checkpoint observations are not independent). Kruskal arms do not differ detectably on reported acquisition metrics. Native DFS initializes better than all recipients; recipients retain better edit-following on the new task (+.11 to +.14 compared with native, as reported). Recipient AUC exceeds scratch only modestly on Bellman-Ford (+.03 to +.04) and reportedly not on Kruskal. Scratch absolute rows, paired-unit manifest and interval construction not supplied. Small positive Bellman-Ford/DFS contrasts are not zero; source training cost differs (~1.8x for causal arms), so they do not establish matched-compute benefit. Acquisition result is specific to full fine-tuning of recipients, not a test of independent executable context reuse or frozen-component acquisition. No causal-fidelity surrogate for acquisition established. Preserve nested source/recipient/target structure for inference; report paired effects and uncertainty, not a definitive equivalence claim from near-zero correlations.

Extra 210 fits (Prim and compute-matched) remain incomplete at report time (133–140 completed). Do not treat as completed. Researcher intends to copy artifacts, stop pod early, and commit raw results/script separately. No live job control or raw data access by this writer.
