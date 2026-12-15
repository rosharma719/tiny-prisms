# Runpod overnight results

The first results replicate a gap between size generalization and causal fidelity. Triangle trained on 8–16-node graphs reproduced all 32 unedited 128-node graphs in both CUDA seeds. Both seeds failed the existing 90% threshold on the loop-1 shift edit. The original gate requires that threshold on all four edit conditions.

## Early Gate 1 results

All rows use 3,000 updates and learning rate 0.003. Counts are relative to the frozen teacher. The Port reproduced all stored upstream decisions, and the teacher and persistence controls returned the expected recomputation scores on the CUDA smoke panel.

| Architecture and training sizes | Seed | Exact at 64 nodes | Exact at 128 nodes | Shift after loop 1 | Swap after loop 1 | Shift after loop 2 | Swap after loop 2 | Training |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Triangle, 8–16 | 0 | 32/32 | 32/32 | 111/196 | 203/221 | 93/113 | 110/124 | 180 s |
| Triangle, 8–16 | 1 | 32/32 | 32/32 | 120/196 | 194/221 | 94/113 | 117/124 | 180 s |
| Triangle, 16 | 0 | 32/32 | 32/32 | 101/196 | 194/221 | 95/113 | 112/124 | 191 s |
| Triangle, 16 | 1 | 32/32 | 31/32 | 104/196 | 164/221 | 94/113 | 104/124 | 200 s |
| Step, 8–16 | 0 | 0/32 | 0/32 | 64/196 | 149/221 | 57/113 | 85/124 | 115 s |
| Step, 8–16 | 1 | 1/32 | 0/32 | 71/196 | 160/221 | 60/113 | 93/124 | 116 s |

Both Triangle conditions reproduced all 1,024 unedited 16-node test graphs for both seeds. Step reproduced 1,013 and 1,012. At these budgets, the large unedited size advantage of Triangle over Step did not depend on mixed-size training. The intervention gap remained at the training size, so increasing graph size cannot explain it.

## Initial causal census

Eighteen teachers with a shared pointer-output schema passed native replay parity. Their 153 pairs were compared on 16 support and 16 held-out query graphs, with the same edit types in both splits. Pearson correlations with held-out intervention-response similarity were 0.060 for raw weights, 0.851 for activation CKA, 0.868 for transition CKA and 0.975 for intervention responses. These are descriptive pair scores. Pairs share teachers, and the interventions are familiar. The held-out edit-family and activation substitution experiment is separate.

## Reproducibility

GPU rate reported by the Pod was $0.89/hour. CUDA was available under PyTorch 2.8.0 with CUDA 12.9 on an RTX 4090. The three primary input digests were checked against the staged data.

| Input | SHA-256 |
| --- | --- |
| 16-node and official test graphs | `0f60c976955693d55c9369d1929b874ca17673b933907d8608a94d025de2a5e8` |
| Mixed-size and extrapolation graphs | `9506359d383fe7dfd332ac1d531e0d8815cc6db5c228b89f37aee3f9f9b164a4` |
| Frozen Cold Attention BFS teacher | `d440eb12e71aa1e8636ac441878560760414a0b1b6d7c2f3463b4e2da0a1c5ed` |
