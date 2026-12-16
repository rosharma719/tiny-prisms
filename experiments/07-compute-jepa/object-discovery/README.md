# Compute-JEPA: object discovery and transfer — sandbox follow-up
**14 December 2026 | CPU experiments | Synthetic conditional sequence benchmark**

## Executive findings
- Learned slots did not identify input object groups; at 300 updates, none beat pooling. At 1,200 updates (one seed), all learned predictors reached 100% on familiar programs, but held-out composition fidelity remained below 67%.
- Correlation-based clustering recovered the four hidden input groups after feature reordering (ARI 1.0); structured routing and value-transport prediction achieved 99.41% at 16 support examples, identical to supplied groups. Random groups did not qualify their readout.
- Shuffling traces or mismatching activation gates greatly reduced fidelity of the structured predictor. The whole-support code swap changed predictions to the independently expected other teacher output in 99.92% of disagreements.
- Recipient pseudo-label replay or continued pseudo-label training prevented the sharp loss of fidelity caused by switching to four real examples only. At 120 updates, continued procedural pseudo-label training scored 68.75%, symbolic induction 65.56%, answer-only relational 46.55%, and an extra-label teacher ceiling 73.05%. These are not statistically established wins over symbolic induction.

## 1. Data and splits
Eight programs select one of two permutations of positions 1–3, conditioned on whether input position 0 contains a symbol below 2. The selector is preserved. Inputs enumerate all 256 four-symbol sequences of length four. Programs use branch permutations indexed by `[(0,1,2,3),(0,3,2,1),(0,2,3,1),(0,3,1,2)]`; program pairs are `(i,(i+d)%4)` for i=0..3, d in {1,2}. Program IDs 0,2,4,6 are training and 1,3,5,7 are held out. Two independent dense teachers per program (seeds 101, 202): 16→48→48→16 with GELU, 900 AdamW updates, learning rate .008, batch 64. Teachers train on 192 inputs; all 16 achieve 100% exact on 64 query inputs. The fixed seed 927 partitions inputs into 128 meta-training, 64 support and 64 query; meta-training episodes do not see support/query input IDs. The teacher training input set includes support inputs, by design. There are 512 held-out teacher/query pairs per metamodel seed. Scores are exact full four-symbol agreement with the teacher, not partial cell accuracy. This is a tiny, reused synthetic task universe; no external checkpoint was run.

## 2. Observations and latent prediction
For each support input, capture x, teacher output y, intermediate preactivations u and v and signed end-to-end local derivative J = W3 diag(GELU′(v)) W2 diag(GELU′(u)) W1. J is normalized by sample RMS. No teacher query execution is exposed to the metamodel at test. The learned arms tokenize the 16 scalar feature coordinates; each token includes coordinate identity, x/y scalar indicators, and corresponding J row and column (50 features). All four learned variants consume the same evidence; the answers-only arm is separately trained with J zeroed. These observations collapse the intermediate path into a Jacobian; they are not a complete procedure trace.
Target encoder: 24-dimensional reconstruction code for J and 16-dimensional output anchor (shared mapping per output position). It is fitted for 300 steps to reconstruct J and classify output tokens, on the first 96 meta-training input IDs. The target code is standardized and frozen. An independent decoder reads only the output-anchor coordinates and is trained for 200 steps on the other 32 training input IDs; neither decoder nor encoder sees withheld program IDs. This is output-anchored latent prediction, not a fully self-supervised JEPA. Decoder accuracy establishes answer readability, not mechanistic fidelity. The preliminary generic decoder was stopped after 86.5% held-out accuracy in seed 11 and 86.9% in seed 22; those runs are excluded. The repaired decoder obtains 100% on all three seeds.
Learned arms: shared token encoder (50→48→24); pooled mean, learned four slots via two Slot Attention-style GRU refinements, slot self-attention, and slot-wise query-dependent retrieval respectively. All use a shared query-conditioning gate and a flat latent prediction head. The latter is an operation-retrieval proxy rather than explicit discovered operation tokens. Oracle: four supplied object groups, Jacobian block routing and known shared symbol layout, learned query-conditioned gate. All fit standardized target latents for 300 updates, AdamW .003, batch 16; support counts sampled from 2,4,8,16. Parameter counts differ; comparisons are step/data-matched but not strictly parameter/FLOP matched.

### Exact held-out results (3 seeds: 11,22,33)
| Arm | Params | 1 | 4 | 8 | 16 | 32 | Swap alternative (16) |
|---|---:|---:|---:|---:|---:|---:|---:|
| pooled | 27281 | 20.18% | 22.46% | 23.44% | 23.96% | 23.63% | 13.18% |
| object | 30425 | 15.76% | 17.38% | 17.51% | 17.58% | 18.23% | 9.61% |
| relational | 35297 | 16.21% | 16.08% | 16.67% | 16.80% | 17.32% | 6.74% |
| object_operation | 37666 | 15.23% | 16.08% | 16.15% | 16.15% | 16.47% | 8.45% |
| oracle | 2418 | 57.10% | 90.76% | 98.05% | 99.67% | 100.00% | 100.00% |
| answers_only | 37666 | 12.50% | 12.50% | 12.50% | 12.50% | 12.50% | 3.10% |

Slot ARI (object / relational / operation): -0.0494, -0.0526, -0.0536. ARI compares hard slot assignment against four ground-truth groups, averaged over observed support examples; 0 is chance agreement, 1 is exact. Slots were not trained with group labels.

### Capacity diagnostic (seed 11; 1,200 updates)
| Arm | Familiar teachers, unseen input | Held-out teachers, unseen input |
|---|---:|---:|
| pooled | 100.00% | 64.06% |
| object | 100.00% | 66.80% |
| relational | 100.00% | 56.64% |
| object_operation | 100.00% | 64.06% |
| oracle | 100.00% | 100.00% |

## 3. Separately discovering the object grouping
Reorder input coordinate IDs using a fixed random permutation (seed 751); fit average-linkage agglomerative clustering with distance 1+Pearson correlation on the 128 training input observations, with four clusters specified. No program labels, output labels, grouping labels or original coordinate order used to fit the groups. Recovered groups are [13, 12, 14, 15, 6, 4, 7, 5, 8, 10, 9, 11, 2, 3, 1, 0] (sizes 4,4,4,4; ARI 1). This is object grouping at the input interface, not distributed object discovery in hidden neural activations. It exploits mutual exclusion of one-hot feature values; no arbitrary rotated basis is tested.
For any group ordering, reorder both axes of J consistently and partition into 4×4 blocks. Double-center each block. Predict routing strength r = log(RMS(block)) and within-block value transport v = centered block/(RMS+.1). The predictor is a learned query-conditioned retrieval gate (48→48→1) that averages support r,v. Train 400 steps on training teachers using MSE(r)+.25 MSE(v), batch 48, support counts 4,8,16,32. An independent decoder fits two scale parameters on actual training r,v and queries, 250 steps; it uses routing softmax and within-group value softmax to transport input features. It does not receive teacher identity or swap labels. Within-group symbol correspondences are not supplied. The decoder uses query inputs, unlike the output-anchor decoder in section 2. The models and targets thus differ; this experiment is a structured alternative, not an ablation of the exact same JEPA.

| Grouping | Actual-target readout | 1 | 4 | 8 | 16 | 32 | Swap alternative (16) |
|---|---:|---:|---:|---:|---:|---:|---:|
| discovered | 98.05% | 56.45% | 89.97% | 96.55% | 99.41% | 99.67% | 99.92% |
| known | 98.05% | 56.45% | 89.97% | 96.55% | 99.41% | 99.67% | 99.92% |
| random | 40.89% | 30.40% | 46.35% | 47.14% | 48.37% | 49.02% | 51.01% |

The discovered and supplied groups differ only by index ordering, hence identical predictions are expected from the permutation-compatible decoder. Random groups fail independent readout qualification; their poor prediction cannot isolate predictor failure. The structured readout is 98.05% exact on actual held-out states; prediction can exceed this because averaging reduces local derivative noise.

| Discovered groups: stress test at 16 observations | Exact |
|---|---:|
| exact | 99.41% |
| shuffled | 39.13% |
| misaligned | 39.19% |
| weights | 49.02% |
| swap_alt | 99.92% |
| swap_original | 0.00% |

Shuffled = reverse support trace ordering, misaligned = permute activation gates relative to teacher weights, weights = linearized W3 W2 W1 (normalized by the original trace RMS, so not a fully independent weights-only baseline). These are inference-time distribution-shift controls, not independently retrained variants. Swap = use another held-out teacher’s entire support evidence while keeping query fixed; score only the 430 teacher-disagreement pairs per seed. No partial operation swap or interventional teacher response is tested here.

## 4. Recipient transfer and replay
Four support cases per teacher, same Dense recipient architecture, initialization seeds, 120 AdamW .008 steps, batch 16. A metamodel or behavioral baseline produces pseudo-labels for 128 training-input IDs; no calls to the held-out teacher on those inputs except extra-label ceiling and scoring. Compare scratch (repeat four answers), two-stage (40 pseudo updates then 80 real-only), replay (40 pseudo then batches of 12 pseudo + four real), and pseudo-only (all 120 use predicted labels). Separate extra-data teacher ceiling uses teacher labels on all 128 inputs, not a budget-matched comparator. Behavioral relational model uses known object grouping and CE (400 updates); symbolic library includes all 16 possible branch pairs, first consistent program selected from four answers. The latter has privileged operation vocabulary. All transfer curves aggregate 24 teacher/seed episodes. No final fidelity threshold of 95% was met on average.

| Source / schedule | 20 | 40 | 80 | 120 |
|---|---:|---:|---:|---:|
| scratch | 0.39% | 0.33% | 0.33% | 0.33% |
| two_stage | 14.13% | 31.45% | 12.57% | 12.11% |
| replay | 14.13% | 31.45% | 47.72% | 58.98% |
| pseudo_only | 14.13% | 31.45% | 51.43% | 68.75% |
| direct_teacher_oracle | 13.41% | 26.82% | 48.76% | 73.05% |
| symbolic / replay | 11.85% | 22.92% | 42.06% | 53.58% |
| symbolic / pseudo_only | 11.85% | 22.92% | 44.21% | 65.56% |
| behavior_relational / replay | 14.58% | 28.06% | 37.57% | 42.77% |
| behavior_relational / pseudo_only | 14.58% | 28.06% | 38.22% | 46.55% |

Mean procedural pseudo-label fidelity on these 24 episodes is 88.51%; symbolic is 88.15% and relational behavior is 62.66%. In the preceding stronger behavioral comparison on the same conditional universe (separate support draws), symbolic induction achieved 91.21% at 4 and 100% at 16 observations; relational answer-only achieved 62.37% and 94.01%. Thus the 12.5% generic answers-only latent model is not the strongest behavioral baseline. We do not establish statistical superiority or end-to-end compute efficiency against symbolic induction.

## 5. Interpretation and next test
The key positive result is recovering a simple object grouping without group labels and then using correctly connected local dynamics to predict conditional computations. It is not yet discovery of arbitrary internal objects or operations. Explicit factorization and the object count remain strong supplied inductive biases. The tiny task family, known coordinate interface, output anchors, and reuse of synthetic benchmarks limit conclusions. Full Tracr/InterpBench, distributed hidden-state objects, recurrent multi-step operations, independent teacher architecture holdouts, and interventions on hidden subspaces remain untested here. The next test should remove known object input coordinates: apply independently randomized basis changes to hidden representations, and identify causal subspaces via activation co-variation plus local Jacobian/JVP and intervention-response evidence. Compare against covariance only, weights only, CKA, exact native architecture, supervised oracle groups and shuffled correspondence. Qualify independent readout and familiar-program fit before withheld compositions. Freeze the grouping and readout before evaluation. Require meaningful mechanism swaps and acquisition to matched high fidelity, not merely a win over scratch.

## 6. Reproduction
Python 3, PyTorch 2.10 CPU, NumPy, SciPy, scikit-learn; scripts set two torch threads. All scripts use the shared definitions at the start of `pilot.py`. Run in this directory:
```bash
python object_discovery.py
python object_capacity.py
python object_grouping.py
python object_replay.py
python object_replay_baselines.py
```
Each script writes a JSON ledger and can be redirected to a log. Measured wall seconds (overlapping runs, not additive or FLOP measurements): discovery: 93.6, capacity: 63.7, grouping: 38.5, replay: 29.5, behavior baselines: 23.9. All final runs completed; the aborted initial decoder run is retained for audit. No repository changes or external benchmark downloads were made.
