# Compute-JEPA — causal trajectory audit
December 14, 2026 | exploratory CPU sandbox results

## Verdict
The earlier result is a successful intervention-transport demonstration, not proof of operation discovery or a unique benefit from procedure. Direct nonlinear recomputation reaches the ceiling. Intervention graph topology recovers the object groups without observing hidden states. Cross-teacher transfer has a low-target-data advantage over direct quadratic ridge, which disappears at 64 or more observations. Conventional transfer learning and matched-budget MLPs remain untested in the transfer comparison.

## 1. Direct recomputation control
Reused the 16 conditional-permutation teachers (eight programs, seeds 101 and 202; two 48-wide GELU hidden layers). Same training split of 128 distinct inputs for regressors and operator fitting; 64 query inputs with 2,587 distinct-index hybrid triples and 1,066 two-edit sequences per teacher. Teacher training uses 192 inputs; query inputs are withheld from teachers as well as regressors. Each trained model is evaluated with its own frozen downstream layer. Metrics are teacher means, not independent triple-level replications.
Direct linear and degree-two ridge use actual edited input one-hot features, centered dual solve, regularization 0.1 times mean centered Gram diagonal plus 1e-6. Direct MLP uses two 48-wide GELU layers, 900 AdamW steps, learning rate .008, batch 64, 5,520 parameters, target MSE in rotated layer-2 space. It sees no action grouping or semantic labels. This is a privileged-input baseline: unlike the transport model, it knows the full edited input at test. It can directly recompute both edit states instead of rolling out its own hidden state. No query target hidden state used for training.

| Method | Single exact | Both exact | Normalized hidden MSE |
|---|---:|---:|---:|
| direct_linear | 32.42% | 15.74% | 0.2131 |
| direct_quadratic | 99.67% | 99.14% | 0.0322 |
| direct_mlp | 100.00% | 100.00% | 0.0307 |
| early | 94.58% | 91.02% | 0.0971 |
| supervised | 99.27% | 97.23% | 0.0435 |
| topology | 99.27% | 97.23% | 0.0435 |

The normalized hidden error is mean squared error divided by squared change from the base state. Despite perfect answer agreement, the MLP does not exactly reconstruct the entire hidden state. Operator transport and direct recomputation solve different inference contracts; the latter is a strong diagnostic, not a matched-compute proof.

## 2. Failure case and intervention topology
Program 7, seed 101: initial grouping ARI .3177; single exact 24.93%, both exact .75%. Supplied grouping/value labels give 100%. A new graph-only method uses the support input IDs as vertices and known anonymous action IDs as edges. In this particular discrete single-coordinate substitution world, an observed triangle with three distinct edge types implies all three action types edit the same object. Union-find on 118 such triangles gives four connected action groups, ARI 1.0. No activations or weights were used for grouping. The recovered groups, with the existing anonymous value/readout/transport fit, give 100% single and both exact on the failed teacher. Other teachers already had correct grouping. This shows the intervention graph itself reveals the latent factors; it is an oracle-like dataset shortcut, not unsupervised discovery in a neural network.

The original cross-layer method receives stable single-object action IDs across layers and knows four groups/four values. Ground truth aligns inferred IDs to the requested named object for evaluation. Early-layer correspondence is privileged structural supervision, even without human names. Both base and donor query activations are supplied. No claim of discovering unrestricted operation identities is justified.

## 3. Cross-teacher alignment and matched-data direct regression
For each of 16 target teachers, choose the same-program other seed and different-program source (program ID +2 mod 8, same seed). Fit source operators on 128 source support states with intervention IDs. Fit bidirectional affine ridge alignment on the same 16, 32, 64, or 128 paired same-input support states. Evaluate on layer 2, with original target continuation, no target labeled intervention fit. The direct target-only baseline receives the edited input and the identical subset of target support states, then fits linear or quadratic ridge with regularization .1 or .01. The table shows quadratic ridge .01 (a post-hoc strong sensitivity setting, not preregistered). All results are descriptive teacher means.

| Paired target observations | Same-program transport | Different-program transport | Shuffled same | Shuffled different | Direct quadratic .1 | Direct quadratic .01 |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 64.11% | 55.13% | 1.36% | 1.41% | 33.48% | 35.43% |
| 32 | 90.30% | 84.07% | 1.90% | 1.67% | 59.14% | 62.89% |
| 64 | 93.10% | 87.99% | 1.13% | 1.36% | 86.55% | 96.89% |
| 128 | 93.50% | 89.50% | 0.15% | 0.09% | 99.67% | 100.00% |

Transfer is useful versus this specific target-only ridge baseline at 16–32 target observations, but at 64–128 observations direct recomputation wins. The comparison does not charge the 128 source states or source fitting, and does not include source-pretrained direct regression, meta-learning, matched-budget MLP, or a direct hidden-only edit predictor with the same information as transport. Next compare those controls on real pretrained models; measure source diversity and cost, not just downstream accuracy. The paired passive observations also share an input interface, so some correspondence is directly recoverable.

## 4. Real-model gate
Attempted DNS/curl access to the released InterpBench repository; sandbox returned Could not resolve host: huggingface.co. The checkpoint download URL https://huggingface.co/cybershiptrooper/InterpBench/resolve/main/2/ll_model.pth was also inaccessible through the web/download bridge. No actual released checkpoint was run. Case 2 is reverse-sequence; case 7 is token histogram and a stronger relational test; use actual trained checkpoint, native hook points, and frozen downstream readout. Pin exact revision and use the benchmark’s native loader/config/token vocabulary. Do not count a compiled or newly trained substitute as a released-model result.

## 5. Reproduction
In the package, run from the extracted directory with Python, PyTorch, NumPy, SciPy and scikit-learn. The files use the common pilot prefix to recreate deterministic teacher training and support splits. Original four scripts and new audit scripts are included with their raw JSON and logs. Set OPENBLAS_NUM_THREADS=2 before running. Run `python causal_subspaces.py`, `python context_transport.py`, `python trajectory_transport.py`, `python cross_teacher_transport.py`, `python recomputation_control.py`, and `python transfer_budget_control.py`. The two new runs took 27.85s and 12.40s respectively (wall seconds reported by scripts).
Environment: Python 3.13.5, torch 2.10.0+cpu, NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0.

No JEPA model, new faculty acquisition or causal equivalence on an external pretrained transformer has been validated by these audits.
