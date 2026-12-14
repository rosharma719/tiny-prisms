# SADL and computation-view ablation — 2026-12-14

## Scope and evidence
Sun et al., [SADL: On the Demand-Supply Geometry of Representation Collapse](https://arxiv.org/abs/2611.21596v1), Nov 16 2026; [official implementation](https://github.com/zju3dv/SADL). In LeWorldModel and INTACT, the authors report 50% to 0% collapse in a ten-seed diagnostic. This is evidence for their tested configurations, not proof that all JEPA objectives or multimodal learning are solved. A subsequent public claim of a complete solution is not yet backed by an independently verifiable new release.

The key mechanism is a hidden common component and spectral concentration in upstream H, concealed by normalization of projected Z. The paper's excitation uses covariance normalized by uncentered energy, and transmission uses ridge-regularized canonical correlation. Demand is the geometric mean of regularizer satisfaction and endpoint excitation. The supply is the lesser of excitation and transmission. A one-sided squared log shortfall updates H but stops gradients into Z. See eqs 2–10 and Appendix B. Exact constant H can have zero supply gradient; prevent collapse rather than assume universal rescue.

Our v2 encoder uses LayerNorm, not the paper's BatchNorm. An identical nullspace mechanism is not established here. The existing variance floor on mean code is kept as demand. We capture H before the final slot LayerNorm, Z afterward, align samples by episode, and compute the primary regularizer on the mean slot code (the same unit as the existing demand), with slot-level diagnostics reported independently. Flattening slots as independent samples could hide collapse across episodes.

## Measured CPU mechanism test
Five seeds; 256 samples, 16 features, fixed random informative weights scaled 0.03, shared bias initially scaled 4. Adam lr .05, 200 steps, only bias trainable. Standardize H across batch to get Z; compare variance-floor demand alone to demand plus 0.01 SADL. This deliberately creates the normalization blind spot, not an end-to-end JEPA test.

| Arm | H sample variation / total energy | H effective rank | H excitation | Z variation fraction | Supply deficit loss |
|---|---:|---:|---:|---:|---:|
| Endpoint only | .001126 | 9.129077 | .004349 | 1.0 | 28.81319 |
| SADL | .996923 | 9.129077 | .760232 | 1.0 | .02192 |

The bias dominates H in the control; both endpoints look normalized. SADL repairs the relative energy deficit. Rank remains unchanged because the informative channel was deliberately fixed. This is a local mechanism confirmation, not evidence of compositional accuracy. Local CPU smoke also checked finite H gradients, no gradient into detached Z, and orthogonal/scale invariance. Repository integration itself has not been executed against the existing teacher banks in this sandbox.

## Run protocol
`python -m atlas.computejepa.sadl_smoke --out sadl_smoke_results.json`

For v2, use identical existing toy/corpus bank, splits, seeds, steps, decoder, and evaluation. Compare baseline (supply-weight 0), SADL at .01, and a direct upstream variance control (supply-mode upstream-var; preselect weight on validation). Example:
`python -m atlas.computejepa.v2 --method obs-jepa --seed 0 --steps 3000 --supply-weight .01 --out sadl_s0.json`
Repeat for obsw-jepa, weights .001/.01/.1 on validation only, three matched seeds. Default loss is unchanged. v2 remains CPU-oriented; GPU port is separate work.

Log initial/final geometry on the fixed training probe (mean code and each slot), and add checkpoints every 500 updates in subsequent sweep. Test same-input different-teacher target variance, input-only R2, code swaps, independently decoded known/unseen programs, evidence scaling K, composition depth and target acquisition compute. Report both pre-normalization and post-normalization effective rank, centered variation and transmission. Use held-out teacher probes as an additional diagnostic, never to tune loss.

Gate: if pre-norm supply is healthy but performance remains flat, don't blame collapse. If SADL improves geometry but not unseen compositions, it is a stability improvement only. If it beats variance controls and improves held-out decoded behavior/transfer at matched budget, then invest GPU time. Retain decoder only for independent evaluation. Do not declare success on geometry alone.

## Proposed multimodal computational JEPA
Views: input/output and counterfactual output changes; hidden trajectory with stable object tracking; signed weight/activation connectivity and local derivatives. Align on the same teacher event and verified causal mechanism across implementations, not merely equal answers. Learn shared latent for dependency transitions plus modality-private latents (mechanistic detail may not be behaviorally identifiable). Mask whole object intervals and cross-predict shared latents, using SADL separately on each interface, not mixed modality covariance. Keep negative controls: mismatched weights/traces, shuffled interventions, same output different mechanism, input-only, modality dropout, answer-only dependency matrix, direct supervised modular learning and symbolic induction. Never force private information to be reconstructed from a modality that cannot observe it.

Separate interventions from masking; measure whether held-out causal effects, compositions and frozen-executor acquisition improve beyond direct recomputation. Use existing qualified CLRS trajectories and filtered InterpBench next, rather than claiming the synthetic result proves a general mechanism.

## Parallel exploratory procedure test
Three independent small modular recurrent teachers trained only on composed-program final answers, but architecture explicitly exposes operation IDs at execution. 1,536 random ungrouped events per teacher; six single-position input edits per event. IDs hidden from clustering, known cluster count 8, fit on two teachers, evaluate the third, label assignment fit only on training teachers. Mean over three leave-one-teacher-out folds.

| View | ARI | Mapped classification accuracy |
|---|---:|---:|
| Input/output only | .0450 | .2029 |
| Signed answer deltas | .0269 | .1669 |
| Soft answer deltas | .0408 | .1984 |
| Answer dependency matrix | .5888 | .6497 |
| Soft answer dependency matrix | .5814 | .6352 |
| Hidden perturbation magnitudes | .5581 | .6068 |
| Signed answer + hidden magnitudes | .5227 | .5998 |
| Shuffled hidden correspondence | .0001 | .1285 |

Initially the hidden response view appeared to dominate; the matched structural behavioral control reverses the claim. Both views identify operations better when represented as source-object to destination-object dependency patterns. This is a modest result with known object positions, supplied segmentation, a common task-conditioned architecture, and KMeans—not discovery of arbitrary circuits. No evidence of unique neural-procedure advantage. This motivates the multimodal experiment above. Full event-pilot source and prior modular runner are intended for a separate follow-up commit.
