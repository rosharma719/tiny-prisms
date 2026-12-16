# Modular computation qualification: Compute-JEPA research sprint
December 14, 2026 | CPU sandbox | exploratory results

## Executive conclusion
A shared recurrent executor with supplied operation routing learns systematic composition on this small benchmark. Separating primitive transitions accelerates acquisition at 600 updates, but a single-seed ceiling sweep shows the outputs-only shared executor reaches the same ceiling. A frozen library of anonymous rules reaches ~99% exact answer accuracy on unseen two-operation compositions after four support examples, under grouped-transition supervision. This is a positive control for reusable execution, not evidence of discovering neural mechanisms from arbitrary teachers.

## Experiment 1 — architecture and trace supervision
Vocabulary 0–6; sequences of length six. Eight primitives: addition by 1 modulo 7, doubling modulo 7, squaring modulo 7, reversal, cyclic right shift, cumulative maximum, max with cyclic left neighbor, and sum with cyclic left neighbor modulo 7. A fixed split withholds six unordered operation pairs (12 ordered pairs), leaving 44 ordered training pairs. Candidate alias checks use 2,048 random probe inputs, not a formal equivalence proof. Test longer programs begin with withheld pairs and have no adjacent identical operations; empirical aliases with training programs are removed. There are 84 depth-three and 574 depth-four programs. Each evaluation draws 512 sequences independently of training RNG, with the same evaluation seeds across methods. Training samples fresh examples on the fly (duplicates may occur). All models receive operation IDs, with a common architecture-specific object interface: sequence positions, relative positional features (self, previous, reverse, prefix, relative distance). The relation features encode task-aligned biases; there is no learned discovery of entities.
Architecture: width 32; four-head relational attention, learned value embeddings, feed-forward residual block, output softmax; the recurrent model reuses a block for each supplied operation. The monolithic baseline has two blocks and a learned program-position embedding (positions 3–4 are untrained, so its depth extrapolation is not a fair standalone comparison). The low-rank bank adds one rank-8 residual adapter per rule. Three shared-executor arms have identical parameters and consume the same inputs and programs, 64 samples/update, 600 AdamW updates (LR .003), seeds 1/2/3. Whole-trace arm predicts intermediate and final labels in an unrolled trajectory. Primitive arm uses the actual intermediate state as the input for the second transition (teacher forcing); the same state labels are used. Outputs-only arm uses the final labels. No output reconstruction of an independently trained teacher, no JEPA, and no external weights.

### Mean ± sample SD, exact sequence accuracy (%)
| Model | Parameters | Seen | Unseen pairs | Depth 3 | Depth 4 | Length 12 |
|---|---:|---:|---:|---:|---:|---:|
| Monolithic | 19863 | 43.3 ± 1.1 | 2.0 ± 0.9 | 0.9 ± 0.7 | 2.0 ± 0.5 | 0.5 ± 0.1 |
| Shared executor / output | 10239 | 57.9 ± 3.4 | 38.3 ± 8.9 | 30.8 ± 5.3 | 26.0 ± 3.7 | 16.5 ± 3.0 |
| Shared executor / whole traces | 10239 | 65.4 ± 4.8 | 48.8 ± 14.2 | 40.4 ± 11.0 | 34.4 ± 7.4 | 28.3 ± 9.1 |
| Shared executor / separated transitions | 10239 | 80.9 ± 7.4 | 73.5 ± 13.8 | 64.5 ± 16.9 | 62.0 ± 12.7 | 36.3 ± 8.8 |
| Low-rank rule library | 14335 | 86.5 ± 2.2 | 82.7 ± 12.0 | 76.1 ± 12.0 | 73.3 ± 7.7 | 41.2 ± 5.9 |

All arms ran three seeds (one fixed program split); test sets are repeated across seeds, so seeds are the training-replication unit. No significance test is claimed. The primitive-vs-whole-trace comparison also changes teacher forcing, which is part of the intervention; it does not isolate boundary labeling alone. A trace arm with teacher-forced segments but no explicit boundaries and a learned boundary arm should follow.

### Single-seed ceiling (1,800 updates)
| Arm | Seen | Unseen pairs | Depth 3 | Depth 4 | Length 12 |
|---|---:|---:|---:|---:|---:|
| Shared executor / output | 99.8 | 100.0 | 100.0 | 100.0 | 99.6 |
| Shared executor / whole traces | 99.6 | 99.4 | 99.6 | 99.4 | 98.4 |
| Shared executor / separated transitions | 99.8 | 99.8 | 100.0 | 99.8 | 97.7 |
| Low-rank rule library | 96.9 | 95.9 | 94.7 | 94.1 | 76.8 |

The outputs-only executor catches up; thus separation accelerates learning in this benchmark, not a demonstrated asymptotic advantage. The adapter bank is weaker at the ceiling in this seed. A single-seed parameter-matched shared extra MLP control (14,335 params, 600 steps, same training distribution, separate evaluation batches) obtains 66.6% unseen-pair accuracy and 33.6% length-12 accuracy vs 68.9% and 34.4% for the low-rank bank in original seed 1; the differences are small and not statistically established.

## Experiment 2 — anonymous rules and frozen composition inference
Train eight anonymous rule embeddings and low-rank adapters using episodes containing eight groups of eight primitive transitions. Each group shares one hidden primitive, and all eight distinct primitives are guaranteed to occur. The groups are randomly permuted. The anonymous method selects a one-to-one assignment minimizing cross-entropy via Hungarian matching on current model predictions, then trains the assigned rule. Labeled control receives true primitive ID. 900 updates, batch 64, seeds 1/2. The extra assignment passes increase compute relative to labeled training; not a matched-FLOP comparison. The known count and grouped examples are substantial supervision.
On a separate set of 512 inputs, align learned rule IDs to actual primitive labels via Hungarian matching for diagnostics. Acquisition enumerates all 56 ordered pairs of distinct learned rules, with no need for semantic names in the full search; the known-training-program-only baseline uses that diagnostic mapping. For each of 12 held-out pairs, evaluate four independent support/query episodes (48 per seed), 16 support and 32 query inputs, testing prefixes K=1,2,4,8,16. Select the pair minimizing support negative log-likelihood; keep executor frozen. The symbolic oracle knows all eight exact primitive functions, and chooses the best support match. The oracle-route arm uses the correct program IDs after diagnostic alignment.

| Support K | Anonymous frozen | Labeled frozen | Symbolic induction | Anonymous known-program-only | Anonymous oracle route |
|---:|---:|---:|---:|---:|---:|
| 1 | 88.93% | 90.14% | 94.21% | 2.02% | 98.96% |
| 2 | 97.40% | 98.31% | 100.00% | 2.73% | 98.96% |
| 4 | 98.96% | 98.31% | 100.00% | 3.32% | 98.96% |
| 8 | 98.96% | 98.31% | 100.00% | 4.04% | 98.96% |
| 16 | 98.99% | 98.31% | 100.00% | 4.46% | 98.96% |

Primitive-level diagonal after alignment: anonymous seed 1 100/100/100/100/100/92.0/99.8/95.9%; seed 2 100/100/100/100/100/95.5/100/99.8%. Functional accuracy is higher than exact route identification (~82% at four observations), partly because different program orders can implement the same function. The symbolic baseline is strongest, and this is not evidence of a unique procedural or JEPA advantage. No new recipient training, no cross-network teacher-to-recipient transfer.

## GPU allocation and next gates
No CUDA device was available locally (PyTorch 2.10 CPU, four effective CPU cores, 4 GiB cgroup RAM). CPU pilot runs took ~98 seconds of summed measured training/evaluation wall time for the 15 main runs, ~103 seconds for the four longer runs (variable host contention), and ~54 seconds for four rule-training runs (excludes route evaluation). No GPU throughput measurements were taken.
1. Calibrate on one GPU with the included device-portable runner; test CUDA and monitor utilization, peak memory and examples/sec. Avoid spending hours on this solved toy universe. The runner adds a parameter-matched shared adapter control, variable-size training and a GRU program encoder with no untrained positional IDs at depth extrapolation. Checkpoint/resume and CPU smoke test passed; CUDA and MPS paths untested.
2. Use GPUs first to build/capture qualified actual teachers: nontrivial InterpBench cases and Cold Attention BFS/Bellman–Ford, plus ContextRNN/multitask RNNs if available. Capture aligned intermediate states, weights, intervention pairs and local Jacobian-vector products, not dense full Jacobians. Use teacher own downstream readouts. Save per-teacher shards and manifest. Include independent seeds and held-out programs; teacher labels only for audit and oracle.
3. On the same corpus compare output-only meta-learning, whole traces, separated primitive traces (known boundaries), inferred boundaries, latent prediction with persistent slots and object masks, and learned production-rule routing. Freeze common executors; compare same target observations and measured FLOPs. Keep direct nonlinear recomputation and symbolic/behavioral induction as controls. Separate held-out inputs, implementations, compositions, size and depth.
4. Scale diversity before width once encoder/predictor capacity and independent readout pass: 35/100/230/1000 programs if compute permits; 3 seeds at key checkpoints; run fixed training-update and matched-compute comparisons. Do not run a full factorial. Model the acquisition curve and count source pretraining, target observations and actual recipient training FLOPs. Stop if no positive scaling or if the strongest baseline matches performance.

### Example commands
```bash
python run.py --steps 600
python router.py
python ceiling/run.py --steps 1800 --seeds 1 --arms shared_output traces primitives bank_primitives
CUDA_VISIBLE_DEVICES=0 python gpu_sweep.py --device cuda --arm shared_output --steps 3000 --seed 1 --width 64 --batch 256 --out runs/shared_s1
CUDA_VISIBLE_DEVICES=1 python gpu_sweep.py --device cuda --arm primitives --steps 3000 --seed 1 --width 64 --batch 256 --out runs/primitive_s1
```
Use separate output directories. Resume same configuration with --resume and higher --steps. gpu_sweep uses CPU-generated batches so profile before large-scale runs. Dependencies: Python, PyTorch, NumPy, SciPy.

## Files
run.py/results.json/run.log: main 15 runs. ceiling/: longer-budget control. router.py/router_results.json/router.log: four runs of frozen rule acquisition. gpu_sweep.py: next-step runner. capacity_control/: one CPU capacity match, with checkpoint omitted from archive. smoke.log: checkpoint/resume smoke test. No repository changes or GPU jobs were made.
