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
| Wanda 50% | 161.7 | 3.5 | 0.9739 | 0.882 | 0.639 | 0.908 | 0.893 | 0.810 | 11 | 1/34 | 1 |
| magnitude 50% | 161.7 | 3.5 | 0.9049 | 0.658 | 0.454 | 0.705 | 0.900 | 0.833 | 7 | 2/34 | 1 |
| Wanda 70% | 104.4 | 5.5 | 0.7902 | 0.384 | 0.219 | 0.794 | 0.814 | 0.679 | 4 | 0/34 | 0 |
| SVD r64 | 240.0 | 2.4 | 0.9725 | 0.894 | 0.783 | 0.801 | 0.923 | 0.849 | 15 | 9/34 | 5 |
| SVD r32 | 121.0 | 4.7 | 0.9362 | 0.832 | 0.693 | 0.641 | 0.712 | 0.759 | 12 | 1/34 | 1 |
| SVD r8 | 31.7 | 18.0 | 0.5698 | 0.256 | 0.199 | 0.357 | 0.473 | 0.559 | 3 | 0/34 | 0 |

Edit columns pool recomputed decisions over all 36 networks. Full table, all ten edit families and
per-network rows: `results/frontier.json`.

**Reading.** These processors are fragile under conventional compression. Only fp16 keeps every
network's computation; INT8 keeps 26 of 36 on both gates, and every method at 4 bits or below, or at
50% sparsity, keeps almost none. Size generalization degrades first (INT8 exact executions at 32
nodes: 92%). A likely cause is the block's hard (straight-through) count bits, which flip under small
weight perturbations. So the frontier a learned codec must beat is currently about 146-286 KiB per
network, roughly 70-140x above the 2 KiB payload the proposal sketches.

**Not yet included, and needed before any comparison:** a sensitivity-aware quantizer (GPTQ or
Optimal Brain Compression style), quantization of SVD factors, released Theta, and direct
distillation into a smaller processor. Round-to-nearest and Wanda are weak baselines; a codec
beating them proves little.
