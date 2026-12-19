# Cross-coordinate computational prediction — CPU pilot (2026-12-19)

## Question and scope

Inspired by [360°-JEPA](https://arxiv.org/abs/2612.22573), test whether explicitly matching representations across exact, function-preserving neural coordinate transformations improves computational extraction. The existing Tiny Prisms census's 90 checkpoint tensors were not present in this execution environment or committed to Git; these are new independently trained dense and graph-recurrent teachers, **not** a replication on Cold Attention/CLRS, nor a reproduction of the visual paper. The experiment uses known hidden-unit permutation correspondences, not discovery of new correspondences. No task labels enter encoder training. All results in this report are descriptive; a single synthetic teacher population/split was used for each architecture, with three metamodel seeds per learned arm.

## Reproduction

Python 3.12 + NumPy only; CPU; set BLAS threads to one. Run from this directory:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python cross_coordinate.py --latent 4 --steps 900 --out results_l4.json
python cross_coordinate.py --latent 8 --steps 900 --out results_l8.json
python recurrent_graph.py --steps 1100 --out graph_results.json --arms same_visible cross_visible wrong ae cross_anchor
python recurrent_graph.py --steps 1100 --out graph_relation.json --arms same_relational cross_relational ae_relational
python recurrent_graph.py --steps 1100 --out graph_causal.json --arms same_causal cross_causal ae_causal cross_behavior
python test_checks.py
```

Code checks: exact graph parameter conjugacy, normalized token permutation transport, teacher-vs-permuted native outputs, and 36 finite-difference checks of recurrent gradients under natural and ablated execution passed. All main graph result metrics were also reproduced exactly on a second run. No GPU used. Each result JSON contains per-seed scores and teacher fidelity statistics. Timings are rough wall time, not compute-matched comparisons.

## Dense pilot

144 independent one-hidden-layer tanh teachers, 24 random nonlinear regression families x 6 seeds; train 72 teachers from 18 families, seen-family held-out 36, unseen-family 36. Teachers fit 4D input / 3D output regression; median normalized task error 0.0124. Each hidden-unit token contains incoming weights, bias, outgoing weights, and repeated global output bias. Encoder (shared local path plus positional global MLP path) produces 4 or 8 scalars per unit. Student and EMA teacher views use exact neuron permutations. Same-frame controls see randomly permuted weights too, but use a matched teacher permutation; cross-frame uses an independent teacher permutation and matches corresponding tokens. Wrong control randomly mismatches token correspondences. Masked arms mask half the student units and predict all teacher units. AE reconstructs weight tokens; cross_anchor adds explicit weight-token reconstruction. Variance floors in JEPA arms resist collapse. Token PCA and random per-token projection have the same latent width. Canonical/spectra/raw are contextual pooled baselines, not matched code width.

Predictor-free evaluation: pool mean + std of encoder tokens for copy retrieval (cross-view), independent same-family retrieval with own copy removed, and a separately trained nonlinear ridge output-coefficient predictor. Separately fit a fresh shared token decoder on training-network weights, reconstruct the target network in its input frame and execute it on 256 independent inputs and edits. Internal intervention zeroes one hidden unit of the original and reconstruction in the permuted frame. The original task family is held out, not merely input examples. Values below are means of three optimizer seeds, except deterministic baselines. Errors are NMSE (relative to teacher signal energy; 1 is approximately zero-prediction on the corresponding target); copy/family retrieval on 36 unseen teachers.

### 4 latent scalars per unit

| Arm | Copy retrieval | Family retrieval | Pooled output NMSE | Token-decoded output NMSE | Input-edit NMSE | Hidden-ablation effect NMSE |
|---|---:|---:|---:|---:|---:|---:|
| token_pca | 100.0% | 88.9% | 1.241 | 1.461 | 1.393 | 0.881 |
| local_random | 100.0% | 86.1% | 1.391 | 1.335 | 1.172 | 0.925 |
| same_visible | 40.7% | 37.0% | 1.310 | 1.293 | 1.375 | 0.986 |
| cross_visible | 100.0% | 58.3% | 1.401 | 1.448 | 1.507 | 0.975 |
| same_masked | 63.9% | 37.0% | 1.312 | 1.231 | 1.179 | 1.025 |
| cross_masked | 88.9% | 39.8% | 1.408 | 2.550 | 1.378 | 1.208 |
| wrong | 79.6% | 39.8% | 1.343 | 1.835 | 1.783 | 1.070 |
| ae | 97.2% | 85.2% | 1.402 | 1.537 | 1.729 | 0.873 |
| cross_anchor | 100.0% | 78.7% | 1.357 | 1.486 | 1.616 | 0.897 |

### 8 latent scalars per unit

| Arm | Copy retrieval | Family retrieval | Pooled output NMSE | Token-decoded output NMSE | Input-edit NMSE | Hidden-ablation effect NMSE |
|---|---:|---:|---:|---:|---:|---:|
| token_pca | 100.0% | 97.2% | 1.294 | 0.659 | 0.538 | 0.527 |
| local_random | 100.0% | 83.3% | 1.679 | 1.016 | 1.134 | 0.741 |
| same_visible | 61.1% | 51.9% | 1.263 | 1.207 | 1.260 | 0.992 |
| cross_visible | 100.0% | 75.0% | 1.504 | 1.163 | 1.308 | 0.858 |
| same_masked | 83.3% | 44.4% | 1.447 | 1.227 | 1.264 | 1.029 |
| cross_masked | 100.0% | 49.1% | 1.461 | 1.777 | 1.771 | 1.140 |
| wrong | 86.1% | 39.8% | 1.538 | 2.248 | 3.291 | 1.073 |
| ae | 100.0% | 93.5% | 1.618 | 0.804 | 0.715 | 0.545 |
| cross_anchor | 100.0% | 88.9% | 1.475 | 0.915 | 0.798 | 0.573 |

## Recurrent graph pilot

60 recurrent graph processors (15 handcrafted graph signal tasks including diffusion, neighborhood extrema and reachability, four independently trained seeds each). 30 training teachers (10 families x 3 seeds), 10 same-family held-out teachers, 20 genuinely unseen-family teachers (five families x four seeds). All 60 trained to NMSE below .091 against their original task on held-out 8-node graphs; median .0152. Processor uses hidden state h of width 8, two recurrent matrices A and N (self and neighbor aggregation), input projection, bias and scalar output. Update is tanh(input + hA + (Gh)N). Teacher training 650 updates, 4 recurrent loops. Each coordinate transformation conjugates both recurrent matrices, reorders input/output weights and hidden states. Each token contains incoming and outgoing rows/columns of recurrent matrices in the transformed frame plus external projection weights. Normalization is permutation-compatible within each recurrent block. Encoder token code width 8 (64 float scalars; teacher has 161 independent float scalars, excluding shared graph architecture). No quantization or accounting for amortized decoder/encoder storage: this is a bottleneck-size comparison, not a claimed bit-rate or compute advantage.

Fresh frozen-encoder decoder: shared node nonlinear ridge decoder of external projection coefficients and shared pairwise nonlinear ridge decoder of directed recurrent edge weights from z_i, z_j and z_i*z_j. Both trained only on training teachers. All arms use the same decoder form and held-out graph samples. The invariant PCA baseline replaces per-unit raw recurrent row/column coordinates with mean, standard deviation, max, min, then trains token PCA on train teachers. It is deliberately architecture-specific and given known group structure. `same/cross/ae_relational` train the encoder with pairwise bilinear edge reconstruction and linear node reconstruction, with or without same/cross JEPA. Causal/behavior arms additionally train through actual recurrent execution, using a temporary decoded processor: natural MSE, and for causal arms a joint input shift plus clamped hidden unit, on fresh training graphs. These heads are discarded for the independent readout. Causal arms receive more computation/evidence than plain arms; compare only same/cross/ae variants with matched evidence. Evaluation uses separate held-out input shift and separate hidden-channel ablation (same intervention *types* were present jointly in causal pretraining, but not the same networks, graph inputs or shift size). Not a claim of wholly unseen intervention families. The longer rollout uses 16 nodes and 8 loops for both source teacher and reconstructed teacher; original teachers' task accuracy at that size is not asserted. The output reconstruction metric measures fidelity to the actual trained teacher, not task accuracy. Copy retrieval and family retrieval use 20 novel-family teachers; seen-family graph split only has one teacher per family, so seen-family retrieval excluding own is structurally zero and not meaningful.

| Arm | Copy retrieval | Family retrieval | Output NMSE | Input edit NMSE | Ablation effect NMSE | 8 loops / 16 nodes NMSE |
|---|---:|---:|---:|---:|---:|---:|
| token_pca | 25.0% | 40.0% | 0.880 | 1.166 | 0.947 | 0.875 |
| invariant_pca | 100.0% | 95.0% | 0.585 | 0.816 | 0.929 | 0.498 |
| same_visible | 23.3% | 28.3% | 1.000 | 0.805 | 1.025 | 0.966 |
| cross_visible | 100.0% | 60.0% | 0.798 | 0.837 | 0.953 | 0.768 |
| wrong | 66.7% | 60.0% | 1.429 | 2.382 | 1.380 | 1.828 |
| ae | 36.7% | 50.0% | 1.102 | 0.632 | 1.014 | 1.007 |
| cross_anchor | 100.0% | 61.7% | 0.818 | 0.911 | 0.986 | 0.845 |
| same_relational | 100.0% | 75.0% | 0.500 | 0.776 | 0.765 | 0.851 |
| cross_relational | 100.0% | 68.3% | 0.572 | 0.840 | 1.036 | 0.653 |
| ae_relational | 100.0% | 66.7% | 0.573 | 0.845 | 0.808 | 0.871 |
| same_causal | 100.0% | 66.7% | 0.679 | 1.134 | 0.901 | 0.675 |
| cross_causal | 100.0% | 63.3% | 0.726 | 0.830 | 0.896 | 0.741 |
| ae_causal | 98.3% | 60.0% | 0.707 | 0.971 | 0.816 | 0.916 |
| cross_behavior | 100.0% | 60.0% | 0.669 | 0.987 | 0.973 | 0.687 |

## Interpretation

- Clear signal for symmetry learning: 100% copy retrieval in dense eight-dimensional and plain recurrent cross-frame arms, with much smaller aligned token displacement than same-frame. Wrong-correspondence predicts a nearly position-insensitive token field within each teacher (low matched AND mismatched errors). The cross-frame model retains token discrimination. Dense PCA already achieves exact copy retrieval and better functional readout.
- On recurrent graph teachers, plain cross-frame reduces reconstruction and rollout NMSE about 20% vs ordinary same-frame JEPA, but the invariant feature PCA baseline still beats it. The graph-specific relational reconstruction constraint removes much of the symmetry problem even without cross-coordinate JEPA. `same_relational` has better output and ablation fidelity than `cross_relational`; `cross_relational` has better extended rollout. There is no consistent added advantage of cross-frame prediction once relations or causal execution are supervised. Adding the causal objective does not beat the invariant PCA on extended rollout and does not unambiguously beat relational-only training. Do not equate improved view agreement with extraction.
- Next decisive test: code-budget matched CLRS census experiment with known joint permutations vs invariant baselines, rich pairwise/edge-aligned tokens, and independent executor. Then remove exact correspondence using paired intervention-response signatures or learned correspondence and require independent teacher/backend transfer. A real compression claim would also count shared decoder parameters, code quantization, acquisition cost and execution fidelity under held-out causal edits; neither pilot does that.
