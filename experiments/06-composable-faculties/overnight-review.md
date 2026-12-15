# Overnight review: Gate 1, dynamics and Gate 2 against controls and published work

Written 2026-12-15 from the CUDA results of the overnight RunPod batch (`results/runpod-2026-12-15-late/`, plus the earlier `results/runpod-2026-12-14/`). Tables come from `atlas/census/overnight_tables.py`. This note reviews the results; it does not replace the run write-ups (`runpod-gate1.md`, `runpod-results.md`).

## Summary

1. **Every simulator architecture fails Gate 1 when trained on natural runs.**
   - Triangle and the teacher's own architecture (replica, trained from scratch) reproduce every unedited run, at 16, 64 and 128 nodes.
   - They recover only 52–70% of recomputed decisions after a loop-1 row shift.
   - Replica is the sharpest case: it could represent the teacher exactly, yet natural runs do not pin down how it behaves off them.
2. **Training on shifted states transfers only partly, and no candidate meets the bar on edit families it never trained on.**
   - Against the compute-matched natural control, loop-1 shift accuracy rises by 34 and 23 points, while swaps (already near 90%) rise by 0–5 points.
   - On two new families, scored here on all 1,024 test graphs:
     - column sign flips after loop 1 gain 15–20 points (54/58% against 39/38%), but stay far below 90%;
     - row deletions stay at 4–8%, against 5–6% without shift training. Every triangle variant fails them, and replica reaches only 9–35%.
   - `runpod-results.md` compares shift training with the original natural arm, not the matched control.
3. **Intervention-trained runs straddle the 90% bar on the familiar families, within noise.**
   - Shift training: seed 0 passes all four edits; seed 1 misses loop-1 shift at 88.3%.
   - Loop-1-weighted training: both seeds miss loop-1 shift on the test panel (89.3% and 89.8%).
   - On the independent 1,024-graph panel, the loop-1-weighted runs miss on loop-2 edits: 87.5% and 87.1–88.5%.
   - With about 100–200 recomputed decisions per condition, one standard error is 2–3 points.
4. **In the dynamics reference, a training-free baseline beats every learned arm.**
   - The baseline maps the nearest network's run through ridge regression fitted on support graphs ("ridge neighbor").
   - Held-out seeds: median rollout error 0.074, against 0.45 for per-network training.
   - Held-out algorithms: 0.31 against 0.45.
   - Shared pretrained models applied without adaptation are worse than persistence.
5. **The Gate 2 conditional models do not condition usefully.** Their rollout error (1.9–3.7) is no better than persistence (median 2.2), and read-out agreement is 0.08–0.39, against 0.72 for per-network training.
6. **Bug in design: the `slots` arm is the `trace` model.** With routing off, four slots weighted 1/4 and rescaled by 4 compute exactly the monolithic hidden-to-readout product. With the same seed, every parameter they use is identical; the unused router is created last. Results match `trace` to about 10⁻⁶ in all four seed and fold cells. Only `gated` tests modularity.

## Gate 1, all CUDA arms

Recomputed-decision accuracy after each early edit, and exact whole-graph agreement with the teacher on unedited graphs. The 16-node test set has 1,024 graphs; the 64-node set (official CLRS-30 test) and the 128-node set have 32 each. Denominators: shift@1 196, swap@1 221, shift@2 113, swap@2 124.

| Arm | Seed | Exact 16 | 64 | 128 | Shift@1 | Swap@1 | Shift@2 | Swap@2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Replica, 160 graphs | 0 / 1 | 100% / 100% | 32 / 32 | 32 / 32 | 70.4 / 58.7 | 89.1 / 92.3 | 69.9 / 76.1 | 88.7 / 91.9 |
| Replica, 16k @16 | 0 / 1 | 100% / 100% | 32 / 32 | 32 / 32 | 67.3 / 64.3 | 92.3 / 92.8 | 72.6 / 76.1 | 91.9 / 91.9 |
| Replica, 16k @8–16 | 0 / 1 | 100% / 100% | 32 / 32 | 32 / 32 | 64.3 / 63.3 | 92.8 / 91.9 | 74.3 / 75.2 | 90.3 / 89.5 |
| Replica, 16k @8–32 | 0 / 1 | 100% / 100% | 32 / 32 | 32 / 32 | 64.3 / 62.8 | 92.3 / 92.8 | 72.6 / 76.1 | 90.3 / 88.7 |
| Triangle, 160 graphs | 0 / 1 | 100% / 99.6% | 32 / 32 | 31 / 31 | 54.1 / 58.7 | 90.0 / 77.4 | 81.4 / 81.4 | 93.5 / 90.3 |
| Triangle, 16k @16 | 0 / 1 | 100% / 100% | 32 / 32 | 32 / 31 | 51.5 / 53.1 | 87.8 / 74.2 | 84.1 / 83.2 | 90.3 / 83.9 |
| Triangle, 16k @8–16 | 0 / 1 | 100% / 100% | 32 / 32 | 32 / 32 | 56.6 / 61.2 | 91.9 / 87.8 | 82.3 / 83.2 | 88.7 / 94.4 |
| Triangle, natural, compute-matched | 0 / 1 | 100% / 100% | 32 / 32 | 32 / 31 | 56.6 / 65.8 | 89.6 / 92.3 | 81.4 / 77.9 | 91.9 / 92.7 |
| **Triangle, shift-trained** | 0 / 1 | 100% / 100% | 32 / 32 | 32 / 31 | **90.8 / 88.3** | 94.6 / 92.3 | 92.0 / 94.7 | 91.9 / 96.0 |
| Triangle, shift-trained, loop-1 weighted | 0 / 1 | 100% / 100% | 32 / 32 | 32 / 31 | 89.3 / 89.8 | 94.1 / 92.3 | 93.8 / 96.5 | 91.9 / 94.4 |
| Same, independent panel (denominators 151 / 208 / 93 / 96) | 0 / 1 | 100% / 100% | | | 90.1 / 90.1 | 93.8 / 94.2 | 92.5 / 87.1 | 87.5 / 88.5 |
| Step, 16k @16 | 0 / 1 | 99.5% / 99.3% | 15 / 8 | 0 / 0 | 33.2 / 35.7 | 61.1 / 57.0 | 60.2 / 56.6 | 71.0 / 58.1 |
| Step, 16k @8–16 | 0 / 1 | 98.9% / 98.8% | 0 / 1 | 0 / 0 | 32.7 / 36.2 | 67.4 / 72.4 | 50.4 / 53.1 | 68.5 / 75.0 |
| Memory, 16k @16 | 0 / 1 | 99.9% / 99.7% | 0 / 0 | 0 / 0 | 13.3 / 23.0 | 26.7 / 38.0 | 20.4 / 42.5 | 58.9 / 54.8 |
| Memory, 16k @8–32 | 0 / 1 | 99.6% / 99.5% | 8 / 4 | 0 / 0 | 26.0 / 25.0 | 30.8 / 40.3 | 30.1 / 36.3 | 67.7 / 57.3 |

**Mac replications** (`results/mac-gate1/`; CPU for 16,000 graphs at 16 nodes, MPS for the size conditions, both seeds, learning rate 0.003 from the sweep). These agree with CUDA within seed noise.
- Replica and triangle reproduce all 32 unedited 64-node graphs in every condition.
- Loop-1 shift recomputation:
  - replica 60–69% across all conditions;
  - triangle 53–61%;
  - step 29–45%;
  - memory 13–24%.
- No Mac run reaches 90% on loop-1 shift.

**Shift training against the matched natural control** (percentage points; seed 0 / seed 1):

| | Shift@1 | Shift@2 | Swap@1 (held-out family) | Swap@2 (held-out family) |
| --- | ---: | ---: | ---: | ---: |
| Gain | +34.2 / +22.5 | +10.6 / +16.8 | +5.0 / 0.0 | 0.0 / +3.3 |

**Reading.**
- Natural accuracy has saturated. The candidates separate on how they respond to edits, which is the measure that matters.
- Replica and triangle agree on every unedited case yet are 10–40 points short on recomputation, so natural agreement says little about causal fidelity. The causal-abstraction literature makes the same point, and it motivates interchange-intervention training.
- The 160-graph conditions do as well as 16,000 graphs on natural runs. Data volume is not what limits either measure.

**Departures from the protocol.** The 90% bar was fixed before the runs, but the denominators are small. Each edit is evaluated on one 256-graph panel at loops 1 and 2, the same loops used in shift training. A fresh panel, other loops and other edit families are needed before calling a pass.

## Held-out edit families (scored on the Mac, 1,024 test graphs)

`atlas/census/heldout_edits.py` applies edits no candidate trained on: zeroing one node's row (delete) and negating one node's column (negate), after loop 1 or 2. It also applies the familiar shift and swap after loop 3, later than any training edit. Recomputed-decision accuracy, with Wilson 95% intervals, is in `results/heldout-edits.json`. The teacher scores 100% and persistence 0% on every family. Values are seed 0 / seed 1.

| Model | Delete@1 (n = 924) | Delete@2 (686) | Negate@1 (1,973) | Negate@2 (1,486) | Shift@3 (80) | Swap@3 (21) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Triangle, shift-trained | 7.7 / 3.6 | 7.6 / 7.3 | **53.8 / 57.8** | 73.1 / 71.5 | **91.2 / 82.5** | 85.7 / 90.5 |
| Triangle, matched natural | 6.0 / 4.9 | 2.6 / 1.9 | 38.6 / 38.2 | 73.1 / 64.5 | 63.7 / 45.0 | 100 / 81.0 |
| Triangle, natural 8–16 | 5.6 / 5.0 | 3.9 / 2.0 | 43.4 / 41.7 | 74.1 / 67.0 | 46.2 / 61.3 | 71.4 / 95.2 |
| Replica, natural 16 | 31.7 / 8.9 | 10.3 / 34.5 | 51.0 / 61.8 | 81.8 / 84.7 | 53.8 / 56.2 | 76.2 / 76.2 |

**Reading.**
- Shift training transfers in part: column flips after loop 1 (+15 and +20 points over the matched control, with intervals of about ±2) and shifts at a later loop (+27 and +38, n = 80).
- It does not transfer to row deletion, which every simulator handles almost never.
- No model approaches 90% on any held-out family.
- Deletion moves the state off the natural manifold, but the teacher's rule handles it exactly. A simulator of the rule, rather than of its natural trajectories, should too.
- These results are the strongest evidence so far that the candidates have learned the teacher's behavior near its natural runs, not its transition rule.

## Dynamics reference (36 census networks, CUDA)

Median rollout error over loops 1–8, normalized per network and loop, and mean read-out agreement after loop 8 (n = 36 per arm):

| Arm | Held-out seed: error | agreement | Held-out algorithm: error | agreement |
| --- | ---: | ---: | ---: | ---: |
| Ridge neighbor (training-free) | **0.074** | **0.91** | **0.31** | **0.75** |
| Per-network scratch model | 0.45 | 0.72 | 0.45 | 0.72 |
| Shared, adapted, aligned | 0.45 | 0.73 | 0.46 | 0.71 |
| Shared, adapted, native | 0.61 | 0.61 | 0.53 | 0.66 |
| CKA neighbor, no ridge | 1.47 | 0.86 | 1.73 | 0.62 |
| Persistence | 2.17 | 0.36 | 2.17 | 0.36 |
| Shared, zero-shot, native | 3.72 | 0.30 | 2.38 | 0.37 |

Amortization gives nothing here. A linear map from another network's run beats every learned transition model. Any learned arm in the pilot must be compared with ridge neighbor, not only persistence and scratch.

**Mac replication.** The original-protocol pilot (`results/dynamics-pilot-mac.json`, CPU, about 20.5 h) gives the same picture:
- shared zero-shot fold means are 2.8–8.6, worse than persistence;
- adapted models are 0.20–0.48;
- the unaligned CKA neighbor is 1.3–2.0.

It predates the ridge-neighbor arm, so it cannot test that comparison.

## Gate 2 conditional arms

Mean rollout error, read-out agreement, and recomputed decisions after a held-out row deletion. Values are given as seed 6101 / 6102. The held-out-seed fold has 12 teachers and the held-out-algorithm fold (BFS, Bellman–Ford, DFS) has 9.

| Arm | Seed fold: error | agreement | edit | Algorithm fold: error | agreement | edit |
| --- | --- | --- | --- | --- | --- | --- |
| trace | 3.10 / 3.50 | 0.31 / 0.27 | 113, 138 of 719 | 1.93 / 1.98 | 0.26 / 0.30 | 43, 36 of 249 |
| view | 2.68 / 2.66 | 0.34 / 0.34 | 187, 286 | 2.27 / 2.34 | 0.25 / 0.08 | 23, 34 |
| gated | 3.01 / 3.18 | 0.39 / 0.32 | 127, 376 | 1.97 / 1.98 | 0.23 / 0.28 | 33, 34 |
| interventional | 3.14 / 3.74 | 0.33 / 0.29 | 44, 126 | 2.08 / 2.06 | 0.26 / 0.30 | 43, 39 |
| endpoint | 3.53 / 3.59 | 0.34 / 0.28 | 56, 96 | 2.02 / 1.98 | 0.28 / 0.30 | 46, 26 |

The two seeds disagree by up to 3× on edit recovery (gated: 127 vs 376), so arm differences are not established. Each arm trained for 650 steps (about 15–40 s). This is a smoke-scale test, not evidence against conditioning in general.

## Where the setup stands against published work

**Teachers and natural execution.**
- **Teachers.** They are the released checkpoints of the Cold Attention paper ("Attention at absolute zero", arXiv 2611.11937; Hugging Face, Apache-2.0). They are trained on CLRS-30 at ≤16 nodes and tested at 64. Our BFS teacher matches gold on every test graph.
- **Published BFS results at 64 nodes** (CLRS-30 out-of-distribution, node-level micro-F1):
  - MPNN 99.89%, PGN 99.63%, Triplet-GMPNN 99.73% (Ibarz et al. 2022, Table 2);
  - Hint-ReLIC 99.00% and G-ForgetNet 99.96%;
  - Discrete NAR 100% at 64 and 100% node- and graph-level up to 1,600 nodes on SALSA-CLRS (Rodionov & Prokhorenkova 2024). It argues that hint supervision with discrete states and hard attention gives exact size generalization.
- **What this means for us.** Gate 1 simulators are supervised on the teacher's full intermediate states, which is denser than CLRS hints. Exact extrapolation to 128 nodes by triangle and replica is consistent with the Discrete NAR finding, so it should not be presented as novel. Our size checks stop at 128 nodes. SALSA-CLRS provides sparse BFS test graphs up to 1,600 nodes and would be the standard harder extrapolation test.
- **Known limitation of our setup.** Our simulators are dense pair-state models with O(N³) cost per loop, which limits how far they can be scaled.

**Interventions.**
- **Hint-ReLIC** (Bevilacqua et al., ICML 2023, arXiv 2302.10258) is the closest prior work. It builds a causal graph of the execution and regularizes hint representations to be invariant across intervened inputs that share a computation step. It reports up to 3× out-of-distribution gains on CLRS-30.
- Our shift training is a form of training on intervened states, so it should be compared with and cited against Hint-ReLIC and interchange-intervention training (IIT; Geiger et al.).
- What we add is evaluation on recomputed decisions, against an exact teacher, with a held-out edit family. That held-out-family evaluation is where shift training currently shows little gain.

**Recovering computation from weights.**
- **InterpBench** (Gupta et al., NeurIPS 2024 Datasets & Benchmarks, arXiv 2407.14494) is the standard testbed with ground-truth circuits: 86 transformers trained with strict IIT, released on Hugging Face (CC-BY). Its weight distributions are closer to naturally trained transformers than Tracr's.
- **Tracr** (Lindner et al., NeurIPS 2023) compiles RASP programs to weights. TracrBench (arXiv 2409.13714) adds 121 validated programs with weights.
- **Published weight-to-program decompilers** recover a functionally equivalent RASP program for over 70% of Tracr models (Thurnherr & Riesen, arXiv 2410.00061). These are the closest published numbers for "computation from weights".
- **Weight-space learning.** Established benchmarks are the model zoos of Schürholt et al. (hyper-representations, SANE, arXiv 2406.09997), the small CNN zoo used by neural functional networks (NFN/DWS), Graph Metanetworks, and ProbeX (arXiv 2410.13569; about 14,000 Hugging Face models).
- **Theta-200M** has no paper. Its claims come from the company README and press, and its training population is Hugging Face models, far from 150k-parameter JAX recurrent blocks. Our census is therefore out of distribution for Theta. The census conclusion (pooled Theta latents do not identify algorithms) stands, but it should not be stated as a general verdict on Theta.

## Recommendations, in priority order

1. **Gate 1 decision:**
   - Add the held-out families above (delete, negate, loop 3) to the protocol as a pre-declared confirmation set, with intervals.
   - Call a pass only if they clear 90% on fresh graphs.
   - On current evidence no candidate qualifies.
   - The next experiment is training on a broader edit distribution, for example random low-rank or row-wise state perturbations, with one family still held out. Compare it with Hint-ReLIC-style invariance regularization.
2. **Credibility of natural execution:** evaluate triangle and replica on SALSA-CLRS BFS graphs at the largest sizes the dense model allows, and report gold accuracy alongside teacher agreement, in the units used by Ibarz et al. and Discrete NAR.
3. **Baselines:**
   - Add ridge neighbor to every dynamics and Gate 2 table.
   - Fix or drop the `slots` arm, for example with a load-balanced or hard-routed four-module model or a per-slot private input projection.
4. **Weight-space claims:**
   - Move the Theta/JEPA comparison to InterpBench and Tracr/TracrBench, where labels are published and decompilation baselines exist.
   - Keep the census as the in-house population.
5. **Resource note:** the Mac's CPU Gate 1 runs (replica at about 22 s per step), its GPU size runs and its dynamics pilot now duplicate completed CUDA results. Stopping them is Rohan's call.

## Sources

- [Ibarz et al. 2022, A Generalist Neural Algorithmic Learner](https://arxiv.org/abs/2209.11142)
- [Rodionov & Prokhorenkova 2024, Discrete Neural Algorithmic Reasoning](https://arxiv.org/abs/2402.11628)
- [Bevilacqua et al. 2023, Neural Algorithmic Reasoning with Causal Regularisation](https://arxiv.org/abs/2302.10258)
- [Minder et al. 2023, SALSA-CLRS](https://arxiv.org/abs/2309.12253) and [code](https://github.com/jkminder/SALSA-CLRS)
- [Cold Attention, Attention at absolute zero (arXiv 2611.11937)](https://www.opentrain.ai/papers/attention-at-absolute-zero--arxiv-2611.11937/)
- [Gupta et al. 2024, InterpBench](https://arxiv.org/abs/2407.14494)
- [Lindner et al. 2023, Tracr](https://arxiv.org/abs/2301.05062); [TracrBench](https://arxiv.org/abs/2409.13714)
- [Thurnherr & Riesen 2024, Neural Decompiling of Tracr Transformers](https://arxiv.org/abs/2410.00061)
- [Schürholt et al. 2024, SANE](https://arxiv.org/abs/2406.09997); [Hyper-representations / model zoos](https://arxiv.org/abs/2110.15288)
- [ProbeX, arXiv 2410.13569](https://arxiv.org/abs/2410.13569)
- [Theta README](https://raw.githubusercontent.com/weightspacelabs/theta/main/README.md)
