# Causal codec: compressing computation, not weights

**Question.** Can a learned codec describe a census processor in fewer bits than conventional
compressors need, at the same natural and counterfactual fidelity? The program (Experiments A-D)
follows the codec proposal of 2026-12-16; this file records what has run.

## 0. Qualification of the torch port (all 36 graph processors)

`atlas/codec/qualify.py`. Every arm executes teachers through the torch port of the census block
(`atlas.census.simulator.embed/census_loop`, `atlas.census.dynamics.readout`), which had been
qualified only on BFS seed 0. On the dynamics-pilot probes (16 support + 16 query graphs per
network, native states stored in float16) all 36 networks agree with native JAX execution on
**100% of decisions at every loop**; rollout error (1 - R^2) is at most 1.5e-7, the float16
storage floor. Each processor block has 146,424 parameters. Result: `results/qualify.json`.

## A. Conventional compression frontier

`atlas/codec/frontier.py`, run on the RTX 4090 (about 8 s per network). Only the processor block
is compressed; matrices (145,408 entries) are compressed, vectors stored at 16 bits in every method.
Each teacher is scored against its uncompressed self on its own task's CLRS sampler: 128 graphs at
16 nodes and 32 at 32 nodes; edits on the teacher's state after loop 1/2/3 on the 128 16-node
graphs, the compressed block continuing from the same edited state. Recomputed decisions are
loop-8 decisions the edit changes that also differ from what the edited state reads.

Gates: preservation = >= 99% decision agreement and >= 95% exact executions (16 nodes); causal =
>= 90% recomputed agreement in every family with >= 50 recomputed decisions (34 of 36 networks
have such a family; the other two count as no evidence, not failure).

| Method | KiB | x | agree 16 | exact 16 | exact 32 | shift@1 | delete@1 | negate@1 | preserve | causal | both |
|---|---|---|---|---|---|---|---|---|---|---|---|
| fp32 | 572.0 | 1.0 | 1.0000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 36 | 34/34 | 34 |
| fp16 | 286.0 | 2.0 | 1.0000 | 1.000 | 0.983 | 1.000 | 0.999 | 0.999 | 36 | 34/34 | 34 |
| INT8 | 145.8 | 3.9 | 0.9987 | 0.990 | 0.920 | 0.993 | 0.986 | 0.992 | 32 | 30/34 | 26 |
| INT4 | 74.8 | 7.6 | 0.9825 | 0.900 | 0.748 | 0.887 | 0.911 | 0.913 | 14 | 6/34 | 2 |
| INT3 | 57.1 | 10.0 | 0.8675 | 0.602 | 0.426 | 0.653 | 0.841 | 0.752 | 6 | 2/34 | 1 |
| INT2 | 39.3 | 14.5 | 0.4945 | 0.114 | 0.033 | 0.387 | 0.314 | 0.458 | 1 | 0/34 | 0 |
| GPTQ 8 | 145.8 | 3.9 | 0.9994 | 0.995 | 0.932 | 0.997 | 0.988 | 0.983 | 35 | 30/34 | 29 |
| GPTQ 4 | 74.8 | 7.6 | 0.9937 | 0.950 | 0.828 | 0.961 | 0.944 | 0.955 | 26 | 16/34 | 13 |
| GPTQ 3 | 57.1 | 10.0 | 0.9866 | 0.926 | 0.760 | 0.925 | 0.907 | 0.887 | 15 | 6/34 | 4 |
| GPTQ 2 | 39.3 | 14.5 | 0.8981 | 0.609 | 0.398 | 0.691 | 0.706 | 0.617 | 8 | 0/34 | 0 |
| Wanda 50% | 161.7 | 3.5 | 0.9739 | 0.882 | 0.639 | 0.908 | 0.893 | 0.810 | 11 | 1/34 | 1 |
| magnitude 50% | 161.7 | 3.5 | 0.9049 | 0.658 | 0.454 | 0.705 | 0.900 | 0.833 | 7 | 2/34 | 1 |
| Wanda 70% | 104.4 | 5.5 | 0.7902 | 0.384 | 0.219 | 0.794 | 0.814 | 0.679 | 4 | 0/34 | 0 |
| SVD r64 | 240.0 | 2.4 | 0.9725 | 0.894 | 0.783 | 0.801 | 0.923 | 0.849 | 15 | 9/34 | 5 |
| SVD r32 | 121.0 | 4.7 | 0.9362 | 0.832 | 0.693 | 0.641 | 0.712 | 0.759 | 12 | 1/34 | 1 |
| SVD r8 | 31.7 | 18.0 | 0.5698 | 0.256 | 0.199 | 0.357 | 0.473 | 0.559 | 3 | 0/34 | 0 |

Edit columns pool recomputed decisions over all 36 networks. Full table, all ten edit families and
per-network rows: `results/frontier-v2.json` (GPTQ added; `frontier.json` is the first run, identical
on the shared methods).

**Reading.** These processors are fragile under conventional compression. Only fp16 keeps every
network's computation. Round-to-nearest INT8 keeps 26 of 36 on both gates; GPTQ, which compensates
each rounding error through the input Hessian, keeps 29 at 8 bits and 13 at 4 bits (round-to-nearest
INT4: 2). Pruning at 50% and rank-64 SVD keep almost none. Size generalization degrades first (INT8 exact executions at 32
nodes: 92%). A likely cause is the block's hard (straight-through) count bits, which flip under small
weight perturbations. So the frontier a learned codec must beat is GPTQ: about 146 KiB per network for
29/36 on both gates, 75 KiB for 13/36, and fp16 (286 KiB) for all. The proposal's 2 KiB payload is
about 37-70x below where any conventional method keeps most networks' computation.

**Not yet included:** quantized SVD factors, mixed precision allocated by sensitivity, released
Theta, and direct distillation into a smaller processor.

## A2. Where conventional compression breaks (fragility localization)

`atlas/codec/fragility.py`, all 36 networks. The block's discrete decisions are 64 threshold bits per
node pair and direction (signs of the first 64 outputs of a and b) and integer count comparisons
built from them; only the threshold bits can flip under small weight error.

- **Flips happen only at near-threshold bits.** 0.47% of the teacher's threshold pre-activations lie
  within 1% of the median |pre-activation|. Under GPTQ-4, 31% of those flip, 2.3% of those within
  1-10%, and essentially none beyond (1e-5).
- **The error is not located in the threshold weights.** Keeping the 64 threshold output columns of
  a and b at fp16 under GPTQ-4 keeps 28/36 networks on the preservation gate, against 27 for an
  equal-storage control protecting the witness columns and 26 for plain GPTQ-4. Restoring any single
  matrix to full precision keeps 27-29/36; quantizing any single matrix alone already loses 3-8
  networks (o and f1 most). Small errors anywhere move the residual state; the near-threshold bits
  convert that into discrete flips.
- **The failure is gradual, not discontinuous.** No graph's rollout state error jumps more than 10x
  within one loop. Disagreement is largest at loop 1 (GPTQ-4 teacher-forced agreement 97.8%) and is
  mostly corrected by loop 8 (99.99%); rollouts compound it only mildly (99.4% vs 99.7% at loop 3).

Consequence for the codec: a weight loss cannot target fidelity. The objective must see the
near-threshold pre-activations and the early-loop decisions, which the causal distortion's state and
decision terms do.

## B1. Canonicalization and linear baselines

Raw output: `results/linear.json`, `results/linear.log` (`atlas/codec/linear.py`).

Setup:
- **Algo split.** 3 folds. Each fold holds out 4 algorithms (12 networks), so all 36 networks are tested once.
- **Seed split.** Within the training algorithms, 16 networks train and 8 are held out per fold (24 tested).
- **Aligned.** Git Re-Basin weight matching to a reference chosen from the training partition only, using the verified symmetries: residual, MLP, count pairs, witness. Alignment leaves every decision unchanged.
- Marginal KiB is the per-network code. Amortized KiB adds the shared part (mean plus bases) divided by 36.

Results ("preserve" is the number of held-out networks that pass the preservation gate):

| split | method | cond | marg KiB | amort KiB | preserve | agree | recomputed |
|---|---|---|---|---|---|---|---|
| algo | mean | raw / aligned | 0 | 7.9 | 0/36 / 0/36 | 0.44 / 0.38 | 0.14 / 0.17 |
| algo | pca16 | raw / aligned | 0.03 | 135 | 0/36 / 0/36 | 0.47 / 0.39 | 0.22 / 0.19 |
| algo | gptq4 | raw / aligned | 74.8 | 74.8 | 26/36 / 25/36 | 0.994 | 0.96 |
| algo | res-gptq4 | raw / aligned | 74.8 | 82.8 | 26/36 / 26/36 | 0.994 | 0.96 |
| algo | gptq3 | raw / aligned | 57.1 | 57.1 | 15/36 / 15/36 | 0.987 | 0.92 |
| algo | res-gptq3 | raw / aligned | 57.1 | 65.0 | 15/36 / 16/36 | 0.987 | 0.92 |
| seed | gptq4 | raw / aligned | 74.8 | 74.8 | 18/24 / 20/24 | 0.994 | 0.96 |
| seed | res-gptq4 | raw / aligned | 74.8 | 82.8 | 18/24 / 20/24 | 0.994 | 0.95–0.96 |
| seed | gptq3 | raw / aligned | 57.1 | 57.1 | 8/24 / 10/24 | 0.987 | 0.88–0.93 |

Reading:
- **Alignment moves networks only slightly closer.** Relative distance to the reference drops from 1.341 to 1.218. Networks of the same algorithm with different seeds stay about as far apart as networks of different algorithms.
- **Shared linear structure carries no usable function.** The population mean and PCA with up to n−1 components fail every network, at chance-level decision agreement (0.38–0.47). This holds with and without alignment.
- **Quantizing the residual from the shared mean is no better than quantizing the weights directly** (26 vs 26 networks at 4 bits).
- **Alignment helps only within an algorithm.** On the seed split it adds 2 networks at 4 and 3 bits. On the algo split it does nothing.
- A codec that beats GPTQ therefore has to get its advantage from something other than a linear weight prior. The behavioral and causal arms in B2 test whether it can.

## C. Decoder-first computational compression (pre-registered before results)

Code: `atlas/codec/executor.py` (its docstring records exactly what each fit receives). Diagnostics: `atlas/codec/failure.py`.

**Question.** Can one shared recurrent executor reconstruct an unfamiliar computation from a compact code, without being told what its operations are? Does exposure to more computations make new ones cheaper to acquire?

**Executor.** A census block of the teachers' own width, with shared weights. A per-network code z conditions it at every recurrent iteration. Conditioning starts near identity (about 1% modulation). There are three conditionings:
- **film** (main): per-channel scale and shift on every layer.
- **inject:** a persistent instruction, a constant shift on every layer, equivalent to z as extra input channels.
- **additive:** a weight-space basis, as in the codec.

There is no encoder, no slots, no operation labels and no primitives.

**Information.**
- Every fit gets the teacher's input embedding and read-out heads, uncharged.
- Evidence graphs come from `codec-graphs.npz`. Evaluation and intervention graphs come from `frontier-graphs.npz` and are disjoint from the evidence.
- States are in Re-Basin aligned coordinates. Alignment uses each network's weights only, never trajectories or interventions. The permutations cost 3,270 bits (ALIGN_BITS) and are reported next to the code rate.
- Algorithm identities are used only to build splits.

**Objectives.**
- b: decisions only.
- bt: decisions plus internal states.
- btc: decisions, states and edited continuations (shift and swap at loops 1 and 2). Edit families shift@3, swap@3, delete and negate are never trained on.

**Splits** (partition 0):
- Training: seeds 0 and 1 of 8 algorithms, 16 networks.
- Held-out networks: seed 2 of those algorithms, 8 networks.
- Held-out algorithms: bellman_ford, dfs, mst_kruskal, mst_prim, all seeds, 12 networks.

**Acquisition baselines**, compared at matched evidence (16 or 128 graphs) and steps (300), with curves at 0, 25, 50, 100, 200 and 300 steps, wall-clock and graph-loops:
- pretrained: a code fitted on the frozen pretrained executor.
- untrained: a code fitted on a frozen random executor of the same shape.
- scratch: an independent block trained from random initialization.
- finetune: all of the pretrained executor's parameters plus the code.

Pretraining cost is reported separately.

**Runs.**
- Main: film, K=128, btc, with all four baselines on all 20 held-out networks.
- Accumulation (headline): film K=128 trained on 1, 2, 4 and 8 families. Subsets are nested within each of two family orderings (shuffle seeds 1 and 2), with evaluation networks, evidence and initialization fixed. Same steps (3,000 × 2 networks × 16 graphs), batch and capacity. Scored on all 12 held-out-algorithm networks.
- Objective ablation: b vs bt vs btc.
- Conditioning: film vs inject vs additive.
- Latent sweep: K = 8, 32, 128, 512 and 2048, with continuous codes quantized to 2, 4, 8 and 16 bits for scoring.
- Stage 0: independent blocks for the 4 held-out-algorithm seed-0 networks, trained 5,000 steps on all 512 graphs.

**Gates**, fixed before results. "Reliably" means at least 95% exact executions on eval16 and at least 90% held-out intervention fidelity.

| Gate | Required finding |
|---|---|
| Reconstruction | Stage 0 independent executors reliably reproduce their teachers. Teachers that fail here are reported but excluded from compression claims. |
| Sharing | The shared executor's training networks with their own codes (16-bit) come within 5 points of Stage 0 on exact and intervention fidelity. |
| Compression | Some K × bits with code ≤ 1 KiB per network keeps the Sharing level. |
| Acquisition | On held-out networks, pretrained reaches a fidelity that scratch and untrained reach only with more evidence or more steps, at matched graph-loops. |
| Abstraction | The Acquisition advantage holds on the held-out algorithms. It also grows with the number of training families, at matched pretraining compute. |

Notes:
- Post-training quantization measures how robust the code is to quantization, not the minimum information needed. If continuous codes work and quantized ones fail, quantization-aware fitting is the follow-up.
- Code rates include the per-code range (32 bits).
- The frozen random executor isolates the value of pretraining. A small independently trained executor, the control for a genuine compression advantage, is deferred.

Only Acquisition and Abstraction are evidence for the foundation-model hypothesis. The others establish feasibility.

Caveat: 16 training networks make this a feasibility pilot, not a scaling law.

## B2. Additive codec arms (results)

Raw output: `results/codec/` (JSONs, logs, `report.txt`). All runs use the algo split, fold 0: the decoder is trained on 24 networks, and the held-out networks are the 12 networks of bellman_ford, dfs, mst_kruskal and mst_prim. K=64 per group. Codes are fitted for 400 steps. "pass" means both gates (preservation and causal).

| arm (cond) | evidence | marg KiB | amort KiB | pass | agree | exact | interv. trained | interv. held-out |
|---|---|---|---|---|---|---|---|---|
| W (aligned) | any | 0.9 | 517 | 0/12 | 0.52 | 0.01 | 0.15 | 0.20 |
| random (raw) | 128 | 0.9 | 517 | 0/12 | 0.73 | 0.14 | 0.20 | 0.24 |
| BB (raw) | 128 | 0.9 | 517 | 3/12 | 0.83 | 0.34 | 0.26 | 0.16 |
| BFC (aligned) | 128 | 0.9 | 517 | 1/12 | 0.81 | 0.29 | 0.29 | 0.23 |
| BFC (raw) | 128 | 0.9 | 517 | 0/12 | 0.82 | 0.36 | 0.32 | 0.22 |
| WFC (aligned) | 128 | 0.9 | 517 | 1/12 | 0.82 | 0.31 | 0.33 | 0.26 |
| WFC (raw) | 128 | 0.9 | 517 | 1/12 | 0.85 | 0.40 | 0.35 | 0.37 |
| scratch (raw, 4 seed-0 networks) | 128 | 286 | 286 | 1/4 | 0.93 | 0.62 | 0.62 | 0.59 |
| GPTQ-4 | – | 75 | 75 | 9/12 | 0.99 | 0.99 | 0.90 | 0.87 |
| GPTQ-3 | – | 57 | 57 | 4/12 | 0.98 | 0.97 | 0.82 | 0.78 |

(`codec-scratch-aligned` comes from an earlier, interrupted launch: evidence 16 only, 0/12 pass, exact 0.14. It is kept for completeness.)

Reading:
- **The additive codec fails every gate.** The best arm, WFC raw, passes 1/12 networks with exact execution 0.40. GPTQ-4 passes 9/12 with exact 0.99.
- **The shared decoder costs more than it saves.** Each held-out network's code is small (under 1 KiB), but the shared decoder amortized over 36 networks adds 517 KiB per network. That is more than fp16 (286 KiB).
- **Code precision is not the bottleneck.** 4-bit and 16-bit codes score the same. The limit is what the decoder can express.
- **Evidence ranks the arms:** weights only < random bases < black-box < white-box (states and edits). Weight-only codes reconstruct neither behavior nor mechanism.
- **Black-box decisions fit behavior but not mechanism.** BB reaches exact 0.34, but its held-out intervention fidelity (0.16) is below the random-decoder control. Seeing internal states and edits (WFC, BFC) roughly doubles intervention fidelity.
- **Raw beats aligned for both white-box arms.** Re-Basin alignment does not make the additive basis easier to use.
- **The 98.6% agreement / 0.8% exact figure was one network** (W, mst_kruskal seed 2, evidence 16). On average, W's agreement is 0.52.
- **Reconstruction itself is feasible; the shared additive decoder is not.** A block trained from scratch on the same evidence and loss beats every codec arm (exact 0.62, interventions 0.59 on the 4 seed-0 networks). This motivates section C.

## D. Next iteration (planned after the frozen queue; diagnosis before any new architecture)

Interpreting C: a negative accumulation curve counts against this combination of representation, executor and acquisition procedure. It cannot show that computational population learning itself fails. The Reconstruction gate is still unresolved.

1. **Where does DFS reconstruction break?** Run on the saved Stage 0 DFS block (`executor-indep-dfs-save.pt`) with `atlas/codec/failure.py`, at 16 and 32 nodes (`--size eval32`):
   - teacher-forced vs autonomous execution, and the first divergent loop for each;
   - single-component oracles, the all-continuous oracle and the everything-replaced oracle;
   - margin-conditioned bit corrections;
   - interventions at loops 1–3.

   Teacher correctness against ground truth by size and loop count comes from `atlas/codec/teacher_sizes.py`, so teacher agreement and algorithmic correctness are reported separately.
2. **Is the teachers' functional geometry compressible?** Finite-horizon sensitivity G_H = Σ_k J_kᵀJ_k for H = 1, 2, 4, 8. Because the processors have thresholds, supplement it with finite perturbations and measured decision flips. Compare equal-rank PCA, observability, balanced and random subspaces. The quantity that matters is autonomous execution fidelity versus retained dimension.
3. **Does functional geometry transfer?** In this order: unseen graphs, function-preserving permutations, seeds of the same algorithm, other algorithms, then other architectures. Use linear alignment and ridge first.
4. **Can direct identification beat neural reconstruction?** Fit the transition with regularized linear regression, low-rank nonlinear regression, paired hidden-state fitting, derivative-constrained fitting and intervention-constrained fitting.

## D0. Teacher correctness by graph size (ground truth, native JAX)

`results/teacher-sizes.json` (`atlas/codec/teacher_sizes.py`). It uses the same evaluation graph seeds as every agreement metric: 16 and 32 nodes, plus 64 nodes (32 graphs). The table gives the share of graphs where every output is right at the census read-out (loop 8) and at loop 16. "Settled" is the share of graphs whose decisions do not change between loops 8 and 16.

| teacher (3 seeds) | 16 nodes, L8 | 32 nodes, L8 / L16 / settled | 64 nodes, L8 / L16 |
|---|---|---|---|
| bfs, articulation_points, topological_sort | 1.00 | 0.97–1.00 / 1.00 / ~1.0 | 0.97–1.00 |
| bridges | 1.00 | 1.00 / 0.97–1.00 / 0.56–0.84 | 1.00 (settled 0–0.22) |
| bellman_ford, dijkstra, dag_shortest_paths, mst_kruskal, mst_prim | 0.97–1.00 | 0.94–1.00 / similar / 0.97–1.00 | 0.62–0.94 |
| strongly_connected_components | 1.00 | 0.81–0.91 / similar / ~1.0 | 0.28–0.41 |
| **dfs** | **1.00** | **0.12–0.22 / 0.78–0.84 / 0.16–0.22** | **0.00 / 0.00** |
| **floyd_warshall** | **0.79–0.88 (L16: 0.57–0.66)** | 0.34–0.47 / 0.00–0.03 | 0.00 |

Reading:
- **DFS's 32-node "collapse" belongs to the teacher's read-out, not the reconstruction.** At 32 nodes the DFS teacher has not finished by loop 8. Its exact accuracy by loop is 0, 0, 0, 0, 0, 0.06, 0.09, 0.19, 0.34, 0.44, 0.59, 0.75, 0.78, 0.84, 0.81, 0.81. So Stage 0's 0.03 agreement at 32 nodes compares the reconstruction with a mid-computation, mostly wrong teacher state. That is a transient, hard to reproduce exactly, and not a measure of whether the algorithm was recovered. DFS needs size-dependent loop counts; upstream's shared-block rule reads DFS after n loops. Its 16-node Stage 0 result (0.945 exact) stands.
- **Floyd–Warshall teachers are not stable even at 16 nodes.** They are correct 0.79–0.88 at loop 8 and get worse with more loops (0.57–0.66 at loop 16). This matches the shared executor's 0.00 exact on Floyd–Warshall training networks: an unsettled read-out is hard to share. Treat it as a reconstruction-difficult teacher, not a compression failure.
- **bridges is correct but never settles** at larger sizes. Its decisions keep changing after loop 8 while staying right, so agreement metrics will undercount reconstructions there.
- For the remaining algorithms, 32-node agreement is a fair proxy, and 64 nodes is past most teachers' range.
- **Consequence for Stage 0 and every 32-node agreement number:** report agreement only where the teacher itself is correct and settled, or compare against ground truth directly.

**Evaluation axes from here on.** Report these separately:
- teacher correctness (ground truth, `results/teacher-sizes.json`);
- teacher agreement (every metric above);
- recipient correctness (reconstruction vs ground truth, using `results/targets.npz` for eval16/32/64);
- convergence fidelity (whether settling and its timing are preserved).

**Teacher classes** are computed from measured dynamics, never from algorithm names. At the evaluation size, *qualified* means correct (≥0.95 exact at loop 8) and settled (≥0.95 unchanged from loop 8 to 16); *unsettled* means correct but not settled; *unqualified* means incorrect, incomplete or unstable.
- At 16 nodes: 31 qualified, 2 unsettled (bridges seeds 1 and 2), 3 unqualified (Floyd–Warshall).
- At 32 nodes: 23 qualified.
- All 12 held-out-algorithm networks are qualified at 16 nodes.

The accumulation summary prints the preregistered aggregate ("all") plus a panel per class.

**Temporal regimes to recover from observed dynamics, never as labels:**
- convergent (most teachers);
- problem-dependent horizon (DFS);
- correct without settling (bridges);
- unstable under more computation (Floyd–Warshall).

Functional importance should be measured as a distribution over horizons (e.g. 1–16 loops), not at one fixed horizon.

## E. Program consolidation (decided 2026-12-16, during the C queue)

Deferred, not cancelled. Code and finished artifacts are kept.
- The conditioning comparison: inject and additive fits. The additive executor's pretraining had already finished, and its checkpoint is kept.
- The K sweep, and the quantization sweep beyond what the main fits score.
- The three-arm objective ablation, to be replaced by a four-arm factorial design.
- GPTQ diagnostics move to CPU.

**Privileged-access caveat for the factorial design.** In `causal_loss`, edited continuations start from the teacher's *edited internal state*, so any arm with causal supervision uses privileged state access even without a trajectory loss. Objective `b` (decisions only, no edits) is the only black-box arm in C. A genuinely black-box intervention arm needs input-level interventions (edited graphs), not state edits. Every arm also receives the teacher's input embedding and read-out heads.

**Four decisive experiments, each with a decision rule:**

| Experiment | Question | Decision rule |
|---|---|---|
| E1 reconstruction | Can an independently trained reasoner be reconstructed, counterfactuals included? | If independent executors cannot reliably reconstruct teachers, stop scaling shared executors. |
| E2 internal access | Does observing computation buy capabilities behavioral learning cannot get as efficiently, out of span included? | If behavioral methods consistently match white-box ones, deprioritize internal extraction. If internal access improves novel-capability acquisition, concentrate resources there. |
| E3 accumulation | Does exposure to more computations lower the marginal cost of an unfamiliar one, against matched random-executor and multitask baselines? | If population pretraining does not improve acquisition, reconsider the current foundation-model design. |
| E4 blind operator discovery | Can an unfamiliar transformation be identified and executed without labels or boundaries? | If continuous operators cannot beat scratch learning, deprioritize operator reuse. If predictive alignment fails despite sufficient evidence, reconsider the shared-state architecture. |

Scale along implementation, compositional and mechanism diversity separately, never as raw network count.

## C. Results (2026-12-16; `runs/codec-pod/`, summary from `python -m atlas.codec.summary`)

Coverage: main-fit shard 3 was still finishing when this was written, so some baseline rows have n=10–11 of the 12 held-out-algorithm networks. All 12 held-out networks are *qualified* teachers at 16 nodes. The class panels therefore equal the preregistered aggregate.

**Gate status (preregistered).**

| Gate | Result | Status |
|---|---|---|
| Reconstruction | Stage 0 exact / held-out interventions: bellman_ford 0.875 / 0.88; dfs 0.945 / 0.60; mst_kruskal 0.984 / 0.85; mst_prim 0.922 / 0.51. None reaches both ≥0.95 and ≥0.90. | **Fail** (mst_kruskal closest) |
| Sharing | Training networks with their own codes: exact 0.70, held-out interventions 0.52. This is far below Stage 0, although on different networks. | **Fail** |
| Compression | Codes lose nothing down to 2 bits: 288 bits per network gives exact 0.70, the same as 16-bit. But that is robustness at a failing sharing level. | Not met (sharing level too low) |
| Acquisition | Pretrained frozen executor + fitted code (2,048 bits) is far below scratch at matched evidence and steps. | **Fail** |
| Abstraction | See accumulation below. | Not met |

Decision rule E1 applies: independent executors do not yet reliably reconstruct the teachers, so stop scaling shared executors.

**Accumulation (E3)**, held-out algorithms, evidence 16 graphs. AUC is the mean of the fitting curve over 0–300 steps. "adv" is the per-network AUC difference against the frozen random executor at matched evidence and steps.

| arm | ordering | AUC exact | AUC interv. | adv exact | adv interv. |
|---|---|---|---|---|---|
| random executor (untrained) | – | 0.080 | 0.205 | 0 | 0 |
| pretrained, 1 family | 1 / 2 | 0.043 / 0.029 | 0.171 / 0.269 | −0.03 / −0.05 | −0.03 / +0.08 |
| pretrained, 2 families | 1 / 2 | 0.088 / 0.034 | 0.231 / 0.252 | +0.02 / −0.04 | +0.04 / +0.06 |
| pretrained, 4 families | 1 / 2 | 0.116 / 0.123 | 0.186 / 0.246 | +0.05 / +0.06 | −0.01 / +0.05 |
| pretrained, 8 families | – | 0.188 | 0.225 | +0.11 | +0.02 |
| scratch (full block) | – | 0.299 | 0.367 | +0.22 | +0.16 |
| finetune (pretrained executor, all parameters) | – | 0.372 | 0.391 | +0.29 | +0.19 |

At 128 graphs the pattern is the same: pretrained 8 families AUC exact 0.194, scratch 0.362, finetune 0.404. The share of networks reaching exact ≥0.5 is 0.36 for pretrained (8 families), 0.36 for scratch and 0.70 for finetune.

Reading:
- **Exact execution improves with training diversity, in both orderings, for frozen codes.** AUC exact goes 0.04 → 0.09 → 0.12 → 0.19 (ordering 1) and 0.03 → 0.03 → 0.12 → 0.19 (ordering 2). The advantage over the random executor goes from −0.03 to +0.11. This is a modest, consistent accumulation signal in exact execution. It comes mainly from mst_kruskal (per-family AUC exact 0.17 → 0.51) and bellman_ford (0.00 → 0.16); dfs stays at 0 throughout.
- **Intervention fidelity does not accumulate.** The advantage stays within ±0.08 with no trend. Frozen codes acquire behavior somewhat; they do not acquire mechanism.
- **The absolute level is below ordinary learning.** A full block trained from scratch on the same evidence and steps beats every frozen-code executor, at roughly 1,000× the per-network bits.
- **Pretraining helps as conventional transfer.** Fine-tuning the pretrained executor beats scratch: AUC exact 0.37 vs 0.30, and exact ≥0.5 reached by 0.70 vs 0.36 of networks at 128 graphs. That is a pretraining benefit through ordinary fine-tuning, not through compact codes.
- **Interpretation, conditional on the failed Reconstruction gate:** this is evidence against this combination of FiLM codes, census executor and code-only acquisition. It does not show that computational population learning fails. The positive exact-AUC trend is worth repeating with a qualified reconstruction target.

## F0. Interim multi-seed factorial and adaptive-context research record (reported; superseded by F's raw artifacts)

See [reported multi-seed factorial](factorial-reported-2026-12-16.md) for the researcher-supplied interim table, missing cells, and matched-compute caveats. See [reported adaptive-context research record](../08-observability-reproduction/reported-adaptive-context-2026-12-16.md) for the synthetic experiments and proposed next benchmark. These notes are not independently reproduced raw artifacts.

## F. Causal factorial, recipient acquisition and the census close-out (2026-12-16 night, RTX 4090)

Raw curves: `results/factorial/` (per run JSON; `.pt` checkpoints kept off-repo in `runs/codec-pod/`), `results/acquire/`
(573 acquisition runs + `*-summary.txt` from `python -m atlas.codec.acquire_summary`), `results/offline/`.

### F1. Four-arm factorial (`atlas/codec/factorial.py`)
Recipients trained from scratch on one census teacher with: b (per-loop decisions), bt (+ teacher state trajectory),
bc (+ own-state edits with teacher-recomputed decisions), btc (both). 1,000 steps, batch 8, 128 evidence graphs.
3 teachers (seeds 0–2) × 3 recipient seeds per algorithm. Held-out edit fidelity = held-out intervention families.

| teacher | b | bc | bt | btc | interaction (teacher-state edits) | interaction (own-state edits) |
|---|---|---|---|---|---|---|
| Bellman-Ford | .13 | .16 | .43 | .64 | +.18 [.11, .25], 9/9 | +.23 [.08, .38] |
| DFS | .15 | .17 | .26 | .32 | +.04 [.02, .07] | +.01 |
| mst_kruskal (exact .98 in every arm) | .50 | .55 | .59 | .62 | −.02 | −.18 [−.33, −.04] |

Internal supervision (trajectories most reliably) raises causal fidelity over behaviour alone; whether trajectories and
interventions are complementary (Bellman-Ford) or substitutes (Kruskal) depends on the teacher. Intervals treat the 9
units as independent although they come from 3 teachers. bc/btc use 1.8× the graph-loops of b/bt; b/bt rerun at 1,812
steps (`factorial-e2-matched`, teacher seed 0) for the acquisition comparison below.

### F2. Does causal reconstruction make new algorithms cheaper to learn? (`atlas/codec/acquire_recipients.py`)
Each recipient is an initialization, fine-tuned on each other held-out algorithm (teacher seed 0) with the behaviour-only
objective, identical batches/evidence/steps (300). Controls: scratch, and the source teacher's own block (native).
AUC = mean exact over the curve.

| source | b | bc | bt | btc | native | paired btc − b |
|---|---|---|---|---|---|---|
| Bellman-Ford | .385 | .395 | .381 | .395 | .386 | +.010 [.002, .018] |
| DFS | .418 | .428 | .435 | .447 | .479 | +.029 [.015, .044] |
| mst_kruskal | .101 | .103 | .095 | .098 | .124 | −.004 |
| mst_prim | .399 | .414 | .423 | .420 | .413 | +.021 [.005, .037] |

Compute-matched (b vs bt at 1,812 steps, teacher seed 0, n = 9): DFS +.039 [.014, .064] (8/9), others null.
Source causal fidelity does not predict acquisition AUC (|r| ≤ .06 for every source). Recipients beat scratch by ≤ .04 AUC.
**Conclusion:** for fine-tuning transfer, faithful causal reconstruction barely changes the cost of learning a new
algorithm. This rejects that transfer mechanism, not frozen-component or context-based reuse.

### F3. Offline evidence banks (`atlas/codec/extract.py`; main's `acquisition_bank.py`, `meta_acquire.py`)
Banks from 9 qualified teachers (Bellman-Ford, BFS, Dijkstra × 3): outputs, early-stop logits, node trajectories,
finite-difference responses, controlled continuations, off-head targets. Frozen ridge readouts on held graphs:
distances and reachability are solved by any teacher evidence; shortest-path counts on BFS teachers drop from .078
(outputs) to .026 (early-stop, 128 graphs) — but the exact predecessor recurrence on the teacher's own outputs gives 0
error on BFS (`path-count-audit.json`), so this is a linearization of output-recoverable information, not privileged
knowledge. Bellman-Ford/Dijkstra counts are informative but no evidence beats outputs by more than ~10%; finite
differences and continuations add little. The BFS meta-training pilot fails its own gate and was not run.

### F4. First real-checkpoint capacity probe (Pythia-14m rev cf967c0, TinyStories validation, Mac CPU)
`experiments/09-public-checkpoint-population/block_gate_v2.py`, layers 0/2/4, MLP replaced in the forward pass.
Native NLL 3.746. Round-to-nearest INT4 (69 KiB) gives equal or lower grafted NLL than variable-projection rank 128
(193 KiB) on every layer (+.13/+.21/+.02 vs +.23/+.22/+.09 nats). NMSE does not predict graft loss (layer 2 linear:
NMSE .012, +.62 nats). Varpro selected its last step everywhere (underfit at 100 steps); one model, one seed.

Pod stopped 23:16Z after all artifacts were copied (1,004 result files verified).
