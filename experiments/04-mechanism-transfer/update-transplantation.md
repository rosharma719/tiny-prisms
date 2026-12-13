# Learning updates and standalone rule integration

The experiments test whether a learned update can be reused, whether transferred rules improve ordinary weight fitting, and how calibration and evidence access affect the intervention.

## Controlled H3 — Transfer an update function

Two released reference implementations ran on local fixtures. In the ICML 2023 code, with the attention projections set analytically, the output matched one batch regression gradient step within 0.000008 on 256 queries. Training the same small linear attention layer gave MSE 1.173 versus 3.259 before fitting and 1.139 for the best scalar gradient step fit on that comparison panel. The learned predictions and gradient-step predictions had correlation 0.998. In the later mesa-optimization release, the recursive attention kernel matched a dense causal ridge solve within 0.000010 over 128 sequences × 16 positions. Standard and custom-backward implementations agreed on the forward values. These reproduce the algebra and a small training result, with a separate training regime from the later paper's autoregressive models. [Gradient-descent paper](https://proceedings.mlr.press/v202/von-oswald23a.html) · [Gradient-descent implementation](https://github.com/google-research/self-organising-systems/tree/3d5547ca48b60ecac459834e2c05c9ff5df87991/transformers_learn_icl_by_gd) · [Mesa-optimization paper](https://arxiv.org/abs/2309.05858) · [Mesa-optimization implementation](https://github.com/mtavit/transformers_mesa_optimization_paper/tree/0512b9b7f9aefd45e84326bff6f5594d52c1a1c8)

In the local transfer fixture, an independently fitted scalar-step recipient and a stronger specialist both infer four-dimensional linear functions from noisy demonstrations. The specialist learns a state-dependent update from the current feature and accumulated feature Gram matrix. A second transfer arm fits a small map from the recipient's current gradient and Gram–gradient product to the donor's update on 192 independent calibration episodes. Both transplant arms use the recipient's own residual, reset the coefficient estimate to zero on every task, and receive no donor predictions or task coefficients at inference. Test functions come from sparse and signed coefficient distributions withheld from Gaussian training. The score is MSE over 12 independent queries per task, with 256 independent tasks per distribution in each of three independently trained pairs.

| Update rule | 1 example | 2 | 4 | 8 | 16 | Integrated MSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary scalar-step recipient | 3.219 | 2.634 | 1.887 | 1.084 | 0.475 | 2.196 |
| Static displacement | 3.220 | 2.636 | 1.890 | 1.087 | 0.479 | 2.197 |
| Shuffled conditioned map | 3.237 | 2.702 | 2.031 | 1.379 | 0.825 | 2.341 |
| Evidence-conditioned map | 2.997 | 2.304 | 1.481 | 0.730 | 0.261 | 1.920 |
| Transplanted update module | 3.038 | 2.378 | 1.562 | 0.767 | 0.262 | 1.964 |
| Direct meta-learning, 64 target updates | 3.094 | 2.465 | 1.684 | 0.893 | 0.353 | 2.050 |
| Transplanted module, 64 target updates | 3.045 | 2.368 | 1.537 | 0.746 | 0.252 | 1.953 |
| Direct meta-learning, 700 target updates | 3.033 | 2.356 | 1.518 | 0.736 | 0.253 | 1.943 |
| Analytic recursive ridge | 2.938 | 1.953 | 0.421 | 0.054 | 0.016 | 1.473 |

All arms start at MSE 4.023 with zero examples. Integrated error is normalized trapezoidal area on log₂(1 + demonstrations), with lower values preferred. At 16 examples, the transplanted module beat ordinary learning on 1,229 of 1,536 paired tasks and lost on 307. With 64 target updates, the warm start beat direct learning on 1,172 tasks and lost on 364. Direct meta-learning at 700 updates beat zero-update module transfer on 818 tasks and lost on 718. The source module costs 700 training updates of 64 tasks each. The result supports reuse of a learned update function in a shared, engineered regression interface. Source training and calibration costs matter for first deployment, and the analytic operator remains much stronger.

## Native H2 — Fold the donor computation into recipient weights

Each English router was trained on four rules, with a different rule withheld from router fitting in each of three lineages. The independently trained English executor already supported all five rules. The integration fitted a map from recipient states to specialist states and folded the map and specialist readout into the English readout. Each budget uses the same number of calibration episodes in all arms, balanced over five rules. A standalone reload uses the English router and its executor. It requires no donor or separately deployed bridge. Every deployed pair has 9,921 parameters, and the fold replaces only the 65-parameter readout. Restoring the original readout restored every baseline prediction.

| Calibration episodes | Folded donor | Direct label ridge | Direct gradient fit | Logit distillation |
| --- | ---: | ---: | ---: | ---: |
| 5 | 137/192 | 135/192 | 161/192 | 161/192 |
| 10 | 169/192 | 171/192 | 158/192 | 162/192 |
| 20 | 159/192 | 159/192 | 163/192 | 163/192 |
| 40 | 159/192 | 159/192 | 167/192 | 171/192 |
| 80 | 177/192 | 176/192 | 166/192 | 169/192 |
| 160 | 179/192 | 179/192 | 168/192 | 166/192 |

The unadapted routers scored 0/192 on the rules withheld from their own fitting. At 160 examples the folded arm and direct label ridge disagreed on two of 192 cases, with one win each. Folded retention was 742/768 versus 739/768 for the original hosts and 740/768 for label ridge. Per-lineage tool time at 160 episodes was about 1.4 ms for either ridge fit, with 126–167 ms of additional donor tracing for folding. The donor folds work as standalone weights at a familiar rule interface. Label ridge achieves the same exact result with fewer dependencies, and the current experiment provides no economic advantage over it.

## Cross-view alignment with sparse calibration

All bridge fits omit the tested rule, including all of its anchors when fitting centering and scaling. The rule remains present in network training. Each budget has four eligible rule classes, with equal anchors per class. Eight nested anchor draws reuse the same 100 test scenes per independently trained lineage. Results use the common factual eligibility intersection across the four methods, of 95, 95 and 96 scene–lineage evaluations. Anchor draws and reused scenes are repeated measurements.

| Training views | 4 anchors | 8 | 16 | 32 | 64 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Single view | 1.75% | 5.03% | 9.75% | 18.44% | 35.53% |
| Shuffled training pairs | 0.92% | 4.33% | 6.73% | 10.18% | 16.78% |
| Same answer, different rule | 0.87% | 4.24% | 7.21% | 15.56% | 31.60% |
| Matched cross-view training | 0.87% | 5.81% | 20.63% | 26.49% | 45.50% |

At 16 anchors, matched training gained 4.74, 25.00 and 2.99 points over single-view training across the three paired lineages. At 64 anchors the gains were 18.82, 11.45 and −0.26 points. This extends the calibration result on familiar rule classes. Generalization to operations withheld from network fitting remains open.

## Qwen intervention diagnostics

The replay evaluated the original 16 Qwen2.5-Math episodes using teacher-forced log probabilities for the correct and alternative numerical completions, including the newline. At one, two and four examples, the matched-direction intervention changed the absolute log-probability margin by a mean of 0.054, 0.039 and 0.039 nats respectively. The norm-matched random direction moved it by 0.052, 0.047 and 0.052. The matched, single-view and opposing-donor directions each flipped one correct preference to incorrect at two examples, with zero compensating flips across the three evidence counts. Erasing the entire excess state at the single evidence-boundary token left the two-shot preference at 15/16 correct and the mean margin at 1.849, versus 1.850 intact.

Blocking attention to the example tokens from the evidence boundary onward at every layer lowered the two-shot mean margin from 1.850 to 0.346 nats, and correct preference from 15/16 to 11/16. The matched donor direction reached 10/16 and a 0.315-nat mean margin under the mask. Copying the entire intact recipient state into the masked boundary reached 12/16 and 0.427 nats. Restoring that single token recovered little of the margin lost by blocking the example tokens.

The results distinguish an intervention with small output effects from the stronger loss when access to example tokens is removed. The single boundary vector in this assay does not carry enough evidence to recover the masked behavior. The regression result tests transferring an update rule in an interface where its inputs and outputs can be specified. Function vectors and task vectors remain baselines for storing and triggering extracted procedures. [Function Vectors](https://arxiv.org/abs/2310.15213) · [Task Vectors](https://arxiv.org/abs/2310.15916)

## Reproduce

```sh
GLASS_PYTHON=runs/emergence/theta-env/bin/python
$GLASS_PYTHON -m atlas.glass.external_assets self-organising-systems mesa-optimization
uv venv --python 3.13 runs/glass/mesa-env
uv pip install --python runs/glass/mesa-env/bin/python jax==0.8.2 dm-haiku==0.0.16 flax==0.12.2
runs/glass/mesa-env/bin/python -m atlas.glass.mesa_reference
.venv/bin/python -m atlas.glass.update_transfer
.venv/bin/python -m atlas.glass.anchor_sweep
.venv/bin/python -m atlas.glass.native_integration
$GLASS_PYTHON -m atlas.glass.qwen_evidence_logits
$GLASS_PYTHON -m atlas.glass.qwen_evidence_logits --block-evidence
```

The run files retain paired episode results and standalone checkpoints locally. Reference parity (`runs/glass/mesa-reference.json`) · Regression episodes (`runs/glass/update-transfer.json`) · Standalone integration (`runs/glass/native-integration.json`) · Anchor draws and outcomes (`runs/glass/anchor-efficiency.json`) · Qwen logit replay (`runs/glass/qwen-evidence-logits.json`) · Qwen evidence masking (`runs/glass/qwen-evidence-logits-masked.json`)
