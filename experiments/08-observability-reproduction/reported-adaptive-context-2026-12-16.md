# Adaptive computational context: reported experiments, 2026-12-16

Provenance: transcribed from the research updates supplied in chat on December 16, 2026. These are **reported results**, not independently reproduced runs. Original training code, per-run data, splits, exact costs and checkpoints for these tables were not supplied to this repository writer. Do not mix them with the independently executable JS controls in this directory. Error is lower-is-better; metric normalization is not specified for every table. Different tables can represent different protocols and should not be pooled.

## 1. Population and representation

Initial population: state dimension 8, 240 independently trained teachers, three source operator families per population, 120 train / 24 validation / 96 held out; familiar, mixed, withheld families. Train horizon 3; evaluation up to 6. Endpoint evidence: input and two-step output. Trajectory: consecutive transitions. Direct: independently queried one-step transitions. Distilled: trajectory plus auxiliary functional-kernel recipient supervision.

| Method | 4 | 16 | 64 |
|---|---:|---:|---:|
| Attention endpoint | .779 | .659 | .613 |
| Attention trajectory | .886 | .809 | .786 |
| Attention direct | .853 | .737 | .704 |
| Generic kernel direct | .821 | .360 | .157 |
| Source functional kernel direct | .678 | .214 | .029 |

Parameters per population: attention 65,736; associative 5,834; uncompressed bank 30,720.

| Method | 8 | 16 | 32 | 64 |
|---|---:|---:|---:|---:|
| Uncompressed bank | .457 | .214 | .075 | .029 |
| Associative | .389 | .202 | .129 | .086 |
| Compact random initialization | .375 | .194 | .111 | .069 |
| Compact teacher initialization | .374 | .159 | .046 | .021 |

| Method | 16 observations/operator | 32 |
|---|---:|---:|
| Generic | .221 | .196 |
| Uncompressed bank | .112 | .038 |
| Unified random | .111 | .058 |
| Unified teacher initialization | .081 | .028 |

| Method | Familiar | Mixed | Unfamiliar |
|---|---:|---:|---:|
| Tuned functional kernel | .174 | .122 | .825 |
| Random unified | .194 | .247 | .591 |
| Teacher initialized unified | .159 | .114 | .651 |

## 2. Coordinate diversity

| Training | 4 | 8 | 16 | 32 | 64 |
|---|---:|---:|---:|---:|---:|
| Single population | .662 | .456 | .281 | .190 | .129 |
| Three populations | .616 | .405 | .231 | .174 | .133 |
| Three + rotation augmentation | .592 | .384 | .199 | .136 | .106 |
| Invariant associative | .614 | .400 | .195 | .120 | .085 |
| Support-conditioned metric | .612 | .406 | .197 | .118 | .084 |

| Method | Familiar | Mixed | Withheld |
|---|---:|---:|---:|
| Single | .281 | .529 | .792 |
| Pooled compact | .231 | .472 | .644 |
| Wider pooled | .222 | .448 | .632 |
| Pooled augmented | .199 | .405 | .585 |
| Tuned generic | .208 | .445 | .661 |
| Invariant associative | .195 | .373 | .548 |

| Initialization, same compact model | 8 | 16 | 32 | 64 |
|---|---:|---:|---:|---:|
| Teacher | .384 | .199 | .136 | .106 |
| Random | .361 | .168 | .121 | .092 |

| Evidence, matched target vectors | 4 | 8 | 16 | 32 | 64 |
|---|---:|---:|---:|---:|---:|
| Independent transitions | .634 | .396 | .208 | .121 | .086 |
| Transitions + directional derivatives | .683 | .497 | .283 | .158 | .098 |

8 transition outputs: .412; plus 8 random weight vectors .400; wrong-teacher .423; correct .357; 16 direct outputs .198.

| Cross teacher-type training | 4 | 8 | 16 | 32 | 64 |
|---|---:|---:|---:|---:|---:|
| Validation-tuned generic | .860 | .710 | .479 | .314 | .181 |
| Original relative-error | .749 | .653 | .499 | .375 | .272 |
| Joint | .720 | .625 | .467 | .339 | .229 |
| Joint expanded kernel | .722 | .625 | .463 | .334 | .221 |

| Method | Familiar | Mixed | Withheld | Six-op composition |
|---|---:|---:|---:|---:|
| Generic | .208 | .445 | .661 | .208 |
| Original pooled | .231 | .472 | .644 | .194 |
| Invariant associative | .195 | .373 | .548 | .162 |
| Rotation-augmented random compact | .168 | .359 | .533 | .147 |

Independent control: [equivariance_control.md](equivariance_control.md). Exact orthogonal equivariance is also a property of generic isotropic kernels; the conditional metric did not substantially beat generic in that control.

## 3. Conditional metrics and connected parameters

Fixed = shared learned kernel; conditional = infer weights/regularization from support; metric = infer read/write metrics; matrix = output-coordinate correlations.

| Method | 4 | 8 | 16 | 32 | 64 |
|---|---:|---:|---:|---:|---:|
| Generic | .703 | .472 | .246 | .178 | .146 |
| Previous compact | .588 | .381 | .234 | .155 | .131 |
| Fixed | .657 | .455 | .257 | .179 | .136 |
| Conditional | .611 | .409 | .230 | .151 | .112 |
| Metric | .620 | .403 | .224 | .153 | .103 |
| Matrix | .620 | .403 | .224 | .153 | .103 |

Seeds 431/432/433 fixed .257/.257/.259; conditional metric .224/.214/.216.

| Evidence | 8 | 16 | 32 | 64 |
|---|---:|---:|---:|---:|
| Outputs | .439 | .222 | .140 | .101 |
| Outputs + correct pairs | .609 | .362 | .175 | .069 |
| Outputs + shuffled pairs | .713 | .425 | .260 | .267 |

| At 64 vectors | Familiar | Mixed | Withheld |
|---|---:|---:|---:|
| Behavioral | .101 | .315 | .346 |
| Connected weights | .069 | .172 | .208 |

| At 32 vectors | Familiar | Mixed | Withheld |
|---|---:|---:|---:|
| Behavioral | .140 | .400 | .424 |
| Random connected weights | .175 | .419 | .454 |
| Magnitude selection + residual | .072 | .035 | .140 |
| Greedy selection + residual | .137 | .083 | .259 |
| Magnitude pruning alone | .112 | .046 | .179 |
| Greedy pruning alone | .154 | .056 | .314 |

| Endpoint refinement | 8 | 16 | 32 | 64 |
|---|---:|---:|---:|---:|
| Original | .430 | .257 | .149 | .100 |
| Refined | .419 | .237 | .128 | .090 |

| Method | Six operators | Twelve |
|---|---:|---:|
| Generic | .222 | .310 |
| Fixed associative | .219 | .313 |
| Conditional metric | .205 | .307 |
| Previous compact | .197 | .276 |

Independent controls: [connected_weight_budget.md](connected_weight_budget.md), [fixed_context_ladder.md](fixed_context_ladder.md). The former shows a partial native function plus residual advantage over behavioral identification, not over full native storage. The latter shows that a restricted linear context loses that advantage; its abundant-data oracle fails on the withheld family.

## 4. Adaptive computational context

| Context scalars | Shallow | Deep |
|---|---:|---:|
| 128 | .279 | .282 |
| 256 | .274 | .233 |
| 512 | .232 | .153 |
| 1024 | .159 | .080 |

| Method | Familiar shallow | Mixed shallow | Withheld shallow |
|---|---:|---:|---:|
| Behavior 16 queries | .216 | .486 | .607 |
| Direct learned weight encoder | .114 | .290 | .372 |
| Checkpoint-to-context | .100 | .249 | .321 |
| Abundant observation context | .091 | .227 | .293 |

| Method | Shallow | Deep | Six-step |
|---|---:|---:|---:|
| Pruning / quantization | .0018 | .1381 | .1971 |
| Pruning + fine-tuning | .0018 | not reported | not reported |
| Independent student 8-bit | .1249 | .1072 | .1378 |
| Adaptive context 8-bit | .0291 | .0438 | .0710 |

| Context inference | Shallow | Deep |
|---|---:|---:|
| Fixed features | .2854 | .2532 |
| Checkpoint coordinates, no refinement | .1143 | .1059 |
| Adaptive identity init | .0291 | .0438 |
| Adaptive checkpoint init | .0205 | .0396 |

Coordinates inferred from behavioral observations: shallow .658, deep .761; from connected weights .458, .549.

| Evidence | 16 | 32 | 64 |
|---|---:|---:|---:|
| Behavior | .427 | .334 | .265 |
| Half behavior | .605 | .480 | .379 |
| Correct connected weights compressed | .648 | .388 | .285 |
| Shuffled connected weights | .736 | .494 | .382 |
| Native fragments + residual | .568 | .337 | .128 |

## 5. Solver and acquisition

| Solver | Shallow | Deep |
|---|---:|---:|
| Adam 80 | .0226 | .0397 |
| Full GN 8 | .0225 | .0406 |
| 256-state GN 16 | .0217 | .0411 |
| 128-state GN 16 | .0222 | .0423 |
| 64-state GN 16 | .0276 | .0497 |

Timing Adam/GN: 48 shallow teachers 3.77/2.37 s; 32 deep teachers 2.82/1.58 s. Hardware and exact timing protocol not supplied.

| Shared model | Shallow | Deep |
|---|---:|---:|
| Original | .0470 | .0591 |
| Continued training | .0470 | .0589 |
| Refinement-aware | .0469 | .0594 |
| Learned init + refinement | .0452 | .0552 |

16 updates: checkpoint vs behavior coordinates shallow .0185/.0221, deep .0386/.0409. Low-evidence original error at 0/2/4/8/16 refinement updates: .394/.438/.413/.404/.420.

| Evidence | 16 | 32 | 64 |
|---|---:|---:|---:|
| Behavior | .508 | .386 | .314 |
| Half behavior | .791 | .476 | .397 |
| Correct connected weights | .602 | .436 | .306 |
| Shuffled connected weights | .599 | .459 | .370 |

| 128 calibration observations | Behavior init | Checkpoint init |
|---|---:|---:|
| Before refinement | .331 | .160 |
| 8 updates | .104 | .044 |
| 16 updates | .086 | .043 |

| Method | Six ops | Twelve ops |
|---|---:|---:|
| Adaptive context 8 GN | .0204 | .0335 |
| Refinement-aware | .0199 | .0312 |
| Native QAT 80 | .0197 | .0307 |
| Native QAT 240 | .0128 | .0200 |

Reported fixed context size: 336 bytes. Total shared decoder, alignment, interface, metadata and amortized costs are not established. Shallow/deep MLP transfer is not arbitrary cross-architecture transfer. Iteration count is not a compute-matched compression comparison.

## 6. Proposed next run (not executed)

Freeze reference adaptive executor; establish abundant-data capacity on genuinely heterogeneous teachers, then compare coefficient-only, random/PCA/learned low-rank adaptations, learned covariance and task-conditioned updates at matched support and compute. Use support-only model selection. Distill connected teacher functions into fixed-size contexts with no native fragments at inference. Learn amortized initialization and refine only when validation supports it. Test independent rotations, trajectory/continuation/behavior evidence and causal fidelity, including matched supervision costs.

Scale cautiously: 500K pilot, then 5M shared model if gates pass; 128/512/1024 teacher population levels are proposed, not completed. Separate implementation, composition and mechanism diversity. Use disjoint teachers/families/architectures; compare strong generic identification, scratch, pretrained fine-tuning, native pruning/QAT, independent distillation, and Theta where applicable. External CLRS/census/InterpBench evaluations should be locked and qualified; shared heads and state mappings must be charged or disclosed. Report acquisition curves, total and marginal bytes, wall time/FLOPs, autonomous rollout and intervention fidelity. Causal reconstruction is not yet demonstrated to improve novel capability acquisition. See [reported factorial results](../07-causal-codec/factorial-reported-2026-12-16.md).

Weight-space literature leads supplied by researcher (not verified in this note): Permutation Equivariant Neural Functionals; Equivariant Architectures for Learning in Deep Weight Spaces; Graph Metanetworks for Processing Diverse Neural Architectures; Graph Metanetworks for Transformer Based Language Models. No new literature review or code implementation is implied by archiving these leads.


## 7. Learned covariance and evidence-dependent refinement (subsequent reported update)

Source: additional researcher-supplied results from the same conversation. Neither raw artifacts nor exact protocol differences between the two covariance tables were supplied; keep them separate.

| Observations | Tuned ordinary ridge | Learned covariance |
|---:|---:|---:|
| 4 | .616 | .590 |
| 8 | .509 | .445 |
| 16 | .379 | .322 |
| 32 | .237 | .215 |
| 64 | .170 | .162 |
| 128 | .136 | .135 |

| Observations | Ordinary ridge | Learned covariance |
|---:|---:|---:|
| 4 | .605 | .544 |
| 8 | .493 | .425 |
| 16 | .365 | .297 |
| 32 | .244 | .215 |
| 64 | .167 | .151 |

| Observations | Previous unrestricted refinement | Tuned ridge, no refinement | Evidence-dependent refinement |
|---:|---:|---:|---:|
| 16 | .664 | .493 | .493 |
| 32 | .688 | .369 | .348 |
| 64 | .396 | .305 | .231 |
| 128 | .125 | .265 | .123 |

Descriptive interpretation: covariance is most helpful at limited observation budgets, with the first table showing a 15.0% relative error reduction at 16 observations and less than 1% at 128. In the second table the 16-observation improvement is 18.6%. Evidence-dependent refinement matches ridge at 16, improves over ridge at 32 and 64, and approaches unrestricted refinement at 128. These are not paired confidence estimates or established improvements across unseen algorithms. Report support-only rank/regularization selection, coordinate transport, population splits, random/PCA covariance controls and acquisition FLOPs before asserting transferable adaptation.

Researcher-reported links to existing work (branch names are provenance, already integrated into main at the time of archiving):

- main: distinguish identification, prediction, execution and integration.
- research/compute-jepa-causal-audit: causal transport helps at low target-data budgets; direct nonlinear recomputation eventually wins.
- claude/project-thread-3i20ri: ContextRNN and Neural Production Systems positive controls.
- research/theta-comparison: released Theta, symmetry-corrected and JEPA representation comparisons.

Current solutions or next steps: evidence-dependent context refinement; covariance in teacher-relative coordinates; static connected-weight estimates or a few Jacobian probes for structural initialization; variable-projection Gauss–Newton for optimization. General coordinate-independent knowledge, cross-algorithm accumulation and integration into existing reasoners remain unresolved.

### Next external gates (proposed, not run)

| Gate | Test | Success condition |
|---|---|---|
| Representation | Optimize executable contexts against actual teacher trajectories | Accurate autonomous execution including intermediate states, with explicit state mappings |
| Structural extraction | Infer contexts from connected weights, activations and interventions | Lower acquisition cost than behavior-only learning at comparable evidence, storage and compute |
| Accumulation | Train on some CLRS algorithms and acquire entirely withheld algorithms | Positive transfer beyond matched conventional pretraining and target-only acquisition |

Use qualified teachers, disjoint graphs/algorithms, explicit interface costs and separate ground-truth correctness, teacher agreement and causal fidelity. Do not scale the failed shared census executor without resolving its reconstruction gate; the adaptive-context substrate is a distinct candidate and needs its own oracle qualification.
