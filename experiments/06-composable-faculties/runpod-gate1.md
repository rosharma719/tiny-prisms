# Gate 1 overnight GPU batch

The first GPU batch tests whether size generalization and recovery after a state edit come apart in the same learned simulator. It uses the frozen Cold Attention BFS teacher and the existing [Gate 1 protocol](simulator-gate.md). The broader schedule also reserves time for comparing shared dynamics, causal response signatures and frozen pretrained model interfaces.

In the local seed-0 pilot, triangle trained on 8–16-node graphs reproduced all 32 unedited 128-node graphs. It recovered 57.1% of recomputed decisions after shifting a row at loop 1 and 82.3% after shifting a row at loop 2. The four edit scores ranged from 57.1% to 91.9%. Triangle trained on just 160 graphs already reproduced 31 of 32 unedited 128-node graphs. The overnight batch checks how much of that behavior survives a new seed and a matched CUDA comparison.

## Run order

| Order | Candidate | Training graphs | Comparison |
| --- | --- | --- | --- |
| 1 | Triangle | 16,000, 8–16 nodes | Replicate the pilot with both seeds |
| 2 | Triangle | 16,000, 16 nodes | Isolate size diversity at a fixed count of available graphs |
| 3 | Step | 16,000, 8–16 nodes | Compare the existing parameter-matched transition baseline |
| 4 | Triangle | 160, 16 nodes | Test how much performance comes from the larger training pool |

Use seeds 0 and 1, 3,000 training steps, learning rate 0.003 fixed from the local sweep, and the existing cubic batch-size schedule. Setup checks teacher parity against the stored upstream trajectories. A short CUDA run checks teacher and persistence controls and supplies separate timing for training and evaluation. Evaluate natural rollouts at 16, 32, 64 and 128 nodes and the four early interventions on the original 16-node panel. Record loop 1–3 teacher-forced and free-rollout accuracy, loop-8 pointer and whole-graph agreement, gold accuracy, and the numerator and denominator of recomputation for each edit. Report any incomplete arm explicitly.

The original Gate 1 bar remains ≥99% pointer agreement, ≥95% whole-graph agreement, and ≥90% recomputed-decision agreement for **each** edit on both seeds. Natural agreement above threshold with any edit below threshold falsifies causal qualification under this training regime. Consistent performance of the 160-graph condition weakens a data-volume explanation. Performance of the parameter-matched Step arm within seed variation weakens an architecture-specific advantage. Existing seed-0 observations informed the run order. Treat the second seed as a replication on the existing panel and reserve independently generated graphs and edit families for subsequent confirmation.

If no candidate qualifies, the next controlled experiment is triangle with edited teaching trajectories versus additional natural trajectories, matched for teacher forward work and measured compute. Generate training edits from training graphs, hold out both graph instances and one edit family, and score recovery on recomputed decisions. A gain confined to familiar edit families would weaken the claim that the model learned a transferable transition rule. If a candidate qualifies, proceed to a held-out-teacher conditional transfer test with matched weight-only, process-only and hybrid evidence and a conventional neural-module baseline. Report total pretraining, acquisition, inference and amortized cost before increasing scale.

## Pod and cost

Use an on-demand RTX 4090 with CUDA. The provisioned Pod quoted $0.89/hour, or about $8.02 in GPU charges for nine hours, under the $20 budget. Count runtime from Pod startup. The launch limits training to 8 hours 30 minutes and starts a separate stop watchdog at about 8 hours 55 minutes. Preserve at least 20 minutes for copying artifacts. Runpod documents a provider-side [stop time](https://docs.runpod.io/pods/pod-lifecycle). The built-in scoped key could read the provisioned Pod and returned 403 for updating that field. The batch therefore uses a separate Pod-local `runpodctl stop pod` watchdog and stops early after the Mac acknowledges the final copy. Verify the Pod actually stops.

The provisioned Pod has no persistent disk. Stream the reports, checkpoints and logs to the Mac throughout the run. A disconnected or sleeping Mac can delay copies, and stopping erases this Pod's local copy. Keep input checksums, the source revision, run settings, GPU and package versions, elapsed time, and live billing rate with the downloaded artifacts.

The simulator source revision for this batch is `720741873ccbb16e5b9ebe3421720006c3ba2190`. Copy the checkout and the following three inputs, then verify the SHA-256 checksums against the Mac.

- `runs/census/simulator/graphs.npz`
- `runs/census/simulator/graphs-sizes.npz`
- `runs/census/cold-attention/census/bfs/seed0/model.safetensors`

From the Pod checkout with NumPy, CUDA PyTorch and safetensors available, pass the absolute UTC Unix timestamp in `TRAIN_UNTIL` and run `bash experiments/06-composable-faculties/runpod-gate1.sh`. The driver saves results under `runs/census/simulator/overnight`. Copy that directory and `runs/census/simulator/simulator.log` after each completed run. The driver writes `exit-status` when it ends, including on a job timeout or failed control.

## Additional tracks

- **Causal repair and size controls.** Fit triangle on training-only shifted states at loops 1 and 2. Retain swaps as an unseen intervention family. Compare the added loss with the natural-only 8–16 run and record the extra teacher rollouts and time. Extend to 8–32 training and add native replica and recurrent-memory comparisons as time allows.
- **Shared dynamics.** Use the released 36 teachers for 12 algorithms, holding out entire seeds and algorithm families. Compare per-network and shared training, persistence, CKA retrieval, and support-only ridge alignment. Cross random exact reindexing of the state channels with a latent prediction loss targeting a fixed projection. Evaluate prediction after previously unseen row-deletion edits. The original teacher heads score the outputs independently. Compare four fixed or gated transition groups with the monolithic predictor at a similar parameter count. Removal tests measure changes in the predicted state. They alone establish no semantic specialization.
- **Causal census.** Compare raw weight, activation, transition and intervention similarity using replay-verified teachers that share the pointer-output schema. Measure held-out endpoint and interventional agreement. Transfer validated by interventions is a stronger criterion than grouping same-task checkpoints.
- **Pretrained integration.** Freeze Qwen3-0.6B and optimize 4, 16 or 64 prefix vectors on support examples for a randomized first map. Compare intermediate residual injection, persistent 16- or 64-slot memory, and rank-4 or rank-16 projection adaptation. Test query prompts and compositions with a new second map. Use absent, random, and wrong-map codes and a textual intermediate control. Separately fit an adapter to Qwen3-1.7B states captured before the second map is revealed and check both a new second map and a paired counterfactual change. This second test measures communication. The first can test teacher-free use of a fitted mapping. Qwen3-0.6B used checkpoint `c1899de289a04d12100db370d81485cdf75e47ca` and Qwen3-1.7B used `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`.

Two qualifying CLRS seeds trigger a third-seed run. A successful third seed triggers warm-start acquisition on Bellman–Ford using 8, 32, 128 and 512 distinct support graphs. All arms share the target teacher's frozen input embedding and output readout. This estimates transition adaptation under access to those target weights. It does not establish general cross-architecture compilation. The Qwen oracle must exceed 80% on single-map queries and 70% on new compositions, with at most 40% on wrong-code compositions for all three seeds at the same interface capacity, before the generated RE-ARC follow-up.

Run the additional scheduler after starting the Gate 1 driver. It waits for the first driver, reserves the Qwen time independently of the CLRS result, and writes a status for each phase. `overnight-status` marks the scheduler's end. A final copy should include this status and `stages.log`, which distinguishes a successful phase, a failed phase and a timed-out phase.
