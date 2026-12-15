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
| Triangle, 160 graphs of size 16 | 0 | 32/32 | 31/32 | 106/196 | 199/221 | 92/113 | 116/124 | 204 s |
| Triangle, 160 graphs of size 16 | 1 | 32/32 | 31/32 | 115/196 | 171/221 | 92/113 | 112/124 | 200 s |
| Step, 8–16 | 0 | 0/32 | 0/32 | 64/196 | 149/221 | 57/113 | 85/124 | 115 s |
| Step, 8–16 | 1 | 1/32 | 0/32 | 71/196 | 160/221 | 60/113 | 93/124 | 116 s |

Both 16,000-graph Triangle conditions reproduced all 1,024 unedited 16-node test graphs for both seeds. Step reproduced 1,013 and 1,012. At these budgets, the large unedited size advantage of Triangle over Step did not depend on mixed-size training. The intervention gap remained at the training size, so increasing graph size cannot explain it.

Triangle trained on 160 available graphs also reproduced 62/64 unedited 128-node cases across both seeds. The lower number of distinct graphs did not remove the architecture's size advantage in this panel. It retained the same loop-1 shift deficit as the larger conditions.

At 128 nodes, Step's loop-2 pointer accuracy was 83.2% and 83.5% when given the correct teacher state. Rolling forward from its own state reduced those scores to 54.6% and 69.8%. Triangle trained on 8–16 nodes scored 92.3% and 93.0% teacher-forced at loop 2 and 91.3% and 88.5% in free runs. The frozen teacher matched the gold BFS tree on all 128-node graphs. Step shows both a local approximation deficit and an error accumulation deficit.

## Training with shifted states

An edited continuation loss used row shifts on training graphs, alternating between loops 1 and 2. It used no row swaps for training. The mixed 8–16-node pool, architecture, learning rate and number of updates were unchanged. Each seed drew 48,000 natural training graphs and generated an additional edited teacher continuation per draw.

| Seed | Shift after loop 1 | Swap after loop 1 | Shift after loop 2 | Swap after loop 2 | Training |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 178/196 | 209/221 | 104/113 | 114/124 | 276 s |
| 1 | 173/196 | 204/221 | 107/113 | 119/124 | 277 s |

Both seeds improved on all four conditions over the original same-seed mixed-size arm. Seed 1 recovered 88.3% of recomputed loop-1 shift decisions, below the 90% bar, so the intervention-trained candidate has not passed the two-seed gate. The comparison matches steps and differs in evidence and training time. The measured-time natural control tests a competing explanation. A separate follow-up emphasizes loop 1 within the same training budget and checks the candidate on a fresh 1,024-graph panel before considering it eligible.

## Initial causal census

Eighteen teachers with a shared pointer-output schema passed native replay parity. Their 153 pairs were compared on 16 support and 16 held-out query graphs, with the same edit types in both splits. Pearson correlations with held-out intervention-response similarity were 0.060 for raw weights, 0.851 for activation CKA, 0.868 for transition CKA and 0.975 for intervention responses. These are descriptive pair scores. Pairs share teachers, and the interventions are familiar. The held-out edit-family and activation substitution experiment is separate.

For held-out row deletion and column sign reversal, natural activation CKA, transition CKA, and familiar intervention similarity correlated with new response similarity at 0.843, 0.852 and 0.835. Familiar intervention similarity correlated with endpoint agreement at 0.933 but with actual substitution success at −0.048. The substitution fit the channel alignment on natural support states and transplanted the aligned change from a source's deleted row into a target's unedited query state. It matched the target's edited continuation on 2,470 of 12,495 changed decisions. The same-task subset reached 292/1,470. The within-teacher control recovered 735/735 changed decisions, and rerunning the cross-teacher comparison reproduced all direction-specific counts. This mechanism gives no evidence that response similarity predicts causal transport, even though the familiar responses characterize behavior.

## Reproducibility

GPU rate reported by the Pod was $0.89/hour. CUDA was available under PyTorch 2.8.0 with CUDA 12.9 on an RTX 4090. The three primary input digests were checked against the staged data.

| Input | SHA-256 |
| --- | --- |
| 16-node and official test graphs | `0f60c976955693d55c9369d1929b874ca17673b933907d8608a94d025de2a5e8` |
| Mixed-size and extrapolation graphs | `9506359d383fe7dfd332ac1d531e0d8815cc6db5c228b89f37aee3f9f9b164a4` |
| Frozen Cold Attention BFS teacher | `d440eb12e71aa1e8636ac441878560760414a0b1b6d7c2f3463b4e2da0a1c5ed` |

## Original Qwen prompt

The three-seed soft-prefix oracle used 32 support examples and evaluated 32 direct mapping queries and 32 new compositions per seed. Each arm receives one independent randomized first map per seed. Direct queries reuse the eight supported keys with new prompt contexts. The composition panel independently randomizes the second map.

| Prefix size | Support exact | Direct query exact | Wrong-code direct exact | New composition exact |
| --- | ---: | ---: | ---: | ---: |
| 4 | 59/96 | 16/96 | 2/96 | 12/96 |
| 16 | 49/96 | 20/96 | 2/96 | 8/96 |
| 64 | 52/96 | 36/96 | 1/96 | 10/96 |

The no-code direct control scored 17/96. The textual intermediate on the composed test scored 14/96. In the separate donor-state assay, Qwen3-1.7B correctly decoded F on 97/288 held-out examples. The adapter recovered both the original answer and the answer after the paired change to G on 4/288 examples. The same adapter given the wrong donor state scored 6/288, while the answer-distillation and shuffled-donor controls each scored 1/288. The donor states were captured before each test mapping G was revealed.

Poor textual competence limited interpretation of this first assay. A disjoint development and validation panel found that a format with an unrelated worked dictionary lookup raised Qwen3-0.6B from 7/32 and 5/32 to 31/32 and 32/32 with the same single-letter token readout. The scheduled follow-up uses this verified textual format.
