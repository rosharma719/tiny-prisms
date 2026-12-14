# External CLRS reconstruction and discovery

This pilot uses the released Cold Attention **census** checkpoints for BFS, Bellman–Ford, and insertion sort. It moves the transfer comparison off the four-cell environment. [Released checkpoints](https://huggingface.co/mohsenvand/cold-attention-clrs30) · [Pinned native implementation](https://github.com/NeoVand/cold-attention/tree/ba996bb14430b330ed9d40fafc1f00f084b2d1ec) · [CLRS](https://github.com/google-deepmind/clrs)

The upstream JAX runtime replayed all registered predictions for the three held-out seed-2 checkpoints on both official splits, which contain 32 cases each at 16 and 64 nodes. The larger inputs exceed the teachers' training sizes. We recorded native pointer trajectories through 16 recurrent loops and resumed the teacher after a pair-state row edit at loop 4. Only released teacher predictions supervise reconstruction. CLRS reference pointers remain evaluation labels. No algorithm identity, operation boundary, or symbolic step is given to the learned compiler. Captures retain loop indices, task-specific raw input fields and the released output interface. We split checkpoint seeds within these three tasks; all three tasks and the one census source architecture occur in training.

## Native preservation

Reversible packing exposes the complete checkpoint to the pinned released Theta model. The upstream runtime consumes its decoded arrays in the original architecture and with the original task interface. Relative L2 weight errors were 15.3% for BFS, 13.9% for Bellman–Ford and 15.7% for insertion sort. A separate functional refinement arm applies six Adam updates directly to the decoded native weights using the same 12 observed natural and edited trajectories available to the recipients. The matched native scratch arm uses the released model initializer and the same optimizer, updates and observations. Both arms report the best support-loss iterate. A frozen-latent refinement variant remains a separate test for this native backend.

| Native model on 64 nodes at loop 8 | BFS teacher pointer / whole cases | Bellman–Ford teacher pointer / whole cases | Insertion sort teacher pointer / whole cases |
| --- | ---: | ---: | ---: |
| Original | 100.0% / 32 of 32 | 100.0% / 32 of 32 | 100.0% / 32 of 32 |
| Theta reconstruction | 100.0% / 32 of 32 | 99.0% / 16 of 32 | 77.1% / 0 of 32 |
| Theta with functional refinement | 100.0% / 32 of 32 | 98.8% / 17 of 32 | 79.2% / 0 of 32 |
| Native scratch distillation, six updates | 42.8% / 0 of 32 | 40.3% / 0 of 32 | 1.6% / 0 of 32 |

Refinement reduced support loss on all three teachers. On insertion sort it improved pointer agreement while every full case still had an error. On active edited pointers in the sorting panel, Theta recovered 26/34 at loop 8 and refinement recovered 25/34. BFS stayed exact at loops 8 and 16. The scratch comparison measures six-update adaptation from one native initializer; training to convergence is a separate budget. Bellman–Ford and sorting show why native layout compatibility and behavioral fidelity need separate qualification. [Theta model card](https://huggingface.co/weightspacelabs/theta-200M)

## Transfer into a recipient

The recipient operates on raw nodes, edges, and predecessor distributions. It uses a shared parameter schema with distinct execution backends. The compiler saw a local pair update and a message-aggregation update during training. Query-key attention over candidate pointers was held out. A fixed scalar descriptor places that backend between the two trained endpoints. This is a test of an unseen execution backend under a shared tensor schema; translation to independently specified parameter schemas remains untested.

For each of three compiler seeds, the compiler saw only native checkpoints 0 and 1 in training. The held-out source was checkpoint 2. Every arm receives the same 12 unlabeled validation probes with the donor's outputs, loop traces, and edited responses. Scratch distillation trains one recurrent recipient for 35 updates. The independent-module baseline fits one recipient per loop over the same 35 updates; outside the training horizon it repeats the last learned module. Limited adaptation starts from compiled weights and updates only on the same support batch, without seeing new probes. The remaining 20 validation cases and all 32 test cases are held out from recipient fitting.

| Recipient and arm | 16-node pointers, loop 8 | 64-node pointers, loop 8 | 64-node pointers, loop 16 | Active edited pointers, loop 8 |
| --- | ---: | ---: | ---: | ---: |
| Exposed message, compiled | 61.1% | 33.6% | 33.6% | 44.9% |
| Exposed message, limited adaptation | 74.7% | 50.3% | 50.3% | 68.6% |
| Exposed message, scratch distillation | 43.0% | 24.1% | 24.1% | 42.0% |
| Exposed message, independent modules | 57.3% | 31.0% | 31.0% | 89.4% |
| Held-out attention, compiled | 51.8% | 32.9% | 32.9% | 42.0% |
| Held-out attention, limited adaptation | 59.5% | 35.4% | 35.4% | 68.3% |
| Held-out attention, scratch distillation | 46.9% | 28.4% | 28.3% | 40.1% |
| Held-out attention, independent modules | 51.1% | 29.3% | 29.3% | 89.4% |

Pointer accuracy is agreement with the original teacher. Active edited pointers are entries where the native edit changed the teacher's answer. All learned recipients scored zero exact whole cases on 64 nodes. The held-out compiler improved pointer agreement over scratch at fixed support, while independent modules agreed much more often on entries changed by the edit. On Bellman–Ford, 8 of 347 cases of consecutive identical visible pointer maps were followed by a changed map at the next loop. The visible pointer interface can hide recurrent information. The results measure this recipient and interface.

The compiler averaged 3.05 CPU seconds to train from cached observations. On the held-out attention backend, compilation took 1.5 ms, limited adaptation 1.37 CPU seconds, scratch distillation 1.36 CPU seconds and independent fitting 1.28 CPU seconds. These are acquisition costs after the native observations are available. The published evaluation scores differ, so the timings provide no crossover at a matched accuracy target.

## Evidence and view ablation

The CLRS evidence ablation adds the complete checkpoint and its tensor-role and shape metadata, the full native pair activations for each observed natural loop and edited continuation, and the visible output traces. The runtime receives raw query inputs and its compiled weights. All arms in this ablation compile into the same message backend and train on the same teachers, support cases and query targets. They use a continuous teacher code. Activation moments summarize each channel over pair positions. A learned map processes those summaries per loop, followed by pooling across loops and support examples. The ordered and row/column invariant weight encoders each consume all values. Row/column pooling is a restricted symmetry baseline that can discard correspondence between layers.

Each episode uses two disjoint probe sets and two functional losses. The multimodal arms use a process-only second view to prevent the pair from being matched merely by copying the same checkpoint. The alignment arm changes only the additional agreement term relative to the symmetry arm. It therefore tests a proposed alignment loss rather than adding a second supervision budget.

| Evidence arm, 96 updates | 16-node pointers | 64-node pointers | Active edits on 64 nodes | 64-node pointers with shuffled checkpoint |
| --- | ---: | ---: | ---: | ---: |
| Complete weights | 54.1% | 29.2% | 41.7% | 29.1% |
| Process and activations | 44.0% | 23.3% | 50.3% | 23.3% |
| Weights, process and activations | 50.5% | 29.9% | 51.6% | 29.9% |
| Symmetry-aware weight processing | 44.3% | 22.5% | 42.0% | 22.5% |
| Symmetry plus matched-view alignment | 48.7% | 26.9% | 40.7% | 26.9% |

Scores are at loop 8. All arms scored zero whole exact cases on 64 nodes. Adding the checkpoint to the process and activation arm improved pointer agreement in this pilot, but switching the checkpoint to another source teacher left the aggregate score unchanged. That swap control provides little evidence that the fusion gained from the *matching* checkpoint. Adding alignment to the restricted symmetry arm raised pointer agreement and lowered active-edit agreement. These results give no basis to scale this representation.

### Matched budget and activation diagnostic

The original pointer-only compiler and the early evidence ablation differed in training schedule, support sampling, and encoder architecture. To isolate two changes, a second comparison kept the CLRS teachers, message backend, support sampling, and objectives fixed while crossing raw activation access with update budget.

| Evidence | Updates | Mean training CPU | 64-node pointer agreement | Active edited pointers |
| --- | ---: | ---: | ---: | ---: |
| Visible traces | 96 | 2.34 s | 35.9% | 47.1% |
| Visible traces and native activations | 96 | 3.66 s | 23.3% | 50.3% |
| Visible traces | 320 | 7.48 s | 53.9% | 68.6% |
| Visible traces and native activations | 320 | 8.86 s | 49.9% | 63.8% |

More updates improved both evidence arms materially on final pointers. The pooled native activation view gave a small causal advantage at the short budget, which reversed at the longer budget. The diagnostic isolates a budget effect and an activation-view effect on this CLRS panel. It leaves the earlier array discrepancy across different teacher populations and compiler architectures unresolved.

### Candidate parameter views

Permuting the census block's feedforward hidden units jointly across its incoming columns, bias entries, and outgoing rows preserved all 9,216 natural pointer reads and 7,488 edited reads across 12 probes of each of the three held-out checkpoints. The audit writes these measured-equivalent checkpoint pairs as candidates for a later cross-weight alignment experiment. This round trained the alignment term on disjoint behavioral probes of the same teacher. General recurrent weight symmetries, cross-architecture positives and learned probe selection are separate tests.

The [discovery protocol](../06-composable-faculties/discovery.md) covers broader teacher pools, coupled weight symmetries, and active probing. The prototype does not infer operation boundaries. Cross-architecture teacher pairs, whole algorithm holdouts, learned active probing, neural RE-ARC and mdlARC reconstruction are still open.

## Reproduce

Use the existing [Theta environment](theta-comparison.md#reproduce). Install `dm-clrs==2.0.3` and `safetensors` in the isolated CLRS environment. The native zoo uses [revision `96c9119`](https://huggingface.co/mohsenvand/cold-attention-clrs30/tree/96c91192b7069b630257559a69b9b4660ab2a0d7). Keep its `census/{bfs,bellman_ford,insertion_sort}/seed{0,1,2}` paths under `runs/census/cold-attention`. The tracked LAPE vectors correspond to the three original seed-2 tensor layouts.

```sh
mkdir -p runs/iteration6/upstream
git clone https://github.com/NeoVand/cold-attention.git runs/iteration6/upstream/cold-attention
git -C runs/iteration6/upstream/cold-attention checkout ba996bb14430b330ed9d40fafc1f00f084b2d1ec
JAX_PLATFORMS=cpu runs/process/clrs-env/bin/python -m atlas.process.clrs_capture
runs/emergence/theta-env/bin/python -m atlas.process.clrs_theta
JAX_PLATFORMS=cpu runs/process/clrs-env/bin/python -m atlas.process.clrs_capture \
  --theta-weights runs/process/clrs-theta-weights --out runs/process/clrs-theta-capture
JAX_PLATFORMS=cpu runs/process/clrs-env/bin/python -m atlas.process.clrs_refinement
JAX_PLATFORMS=cpu runs/process/clrs-env/bin/python -m atlas.process.clrs_capture \
  --theta-weights runs/process/clrs-theta-refined --out runs/process/clrs-refined-capture
JAX_PLATFORMS=cpu runs/process/clrs-env/bin/python -m atlas.process.clrs_refinement \
  --scratch-seed 44 --out runs/process/clrs-native-scratch
JAX_PLATFORMS=cpu runs/process/clrs-env/bin/python -m atlas.process.clrs_capture \
  --replacement-weights runs/process/clrs-native-scratch --out runs/process/clrs-native-scratch-capture
JAX_PLATFORMS=cpu runs/process/clrs-env/bin/python -m atlas.process.clrs_activations
JAX_PLATFORMS=cpu runs/process/clrs-env/bin/python -m atlas.process.clrs_views
.venv/bin/python -m atlas.process.clrs_recipient
.venv/bin/python -m atlas.process.clrs_multimodal
.venv/bin/python -m atlas.process.clrs_multimodal --arms visible --out runs/process/clrs-view-budget-96.json
.venv/bin/python -m atlas.process.clrs_multimodal --steps 320 --arms visible process \
  --out runs/process/clrs-view-budget-320.json
.venv/bin/python -m atlas.process.clrs_metrics
```

[Per-seed metric table](../../runs/process/clrs-reconstruction.parquet)
