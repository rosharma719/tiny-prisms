# Through the Glass — Update portability, routing and accumulation

This sprint treats the update operator as a separate reusable computation. It tests when an updater can move between hosts, whether that move offers an advantage over pretraining on the same source data, and whether prior acquisition helps with a subsequent task.

## Update portability and its cost

The earlier positive result used a fixed four-dimensional module. This comparison trained two dimension-independent recurrent updaters from scratch. One predicts a gain for each coordinate. The other predicts shared gains using a summary of the evidence geometry. Both receive the current input, the accumulated Gram matrix and the recipient's prediction residual. Each resets its coefficient estimate at the start of a task. A module swap moves only the update core and keeps the host gain parameters at their starting values. The full-weight control also carries over the source gain parameters.

Source training uses 11,520 four-dimensional Gaussian linear episodes in each of three lineages. The coordinate donor and ordinary pretrained recipient see the exact same source episodes. Within a target panel, each adapted method sees the same 2,304 target episodes. Direct target training uses those episodes alone. The table gives MSE after 16 demonstrations, on 192 fresh tasks per lineage and condition. Each task has eight query points. The raw ledgers include all six evidence counts.

| Target task | Scalar update | Frozen donor | Direct target | Ordinary pretraining | Module transfer | Full-source warm start | Ridge | Huber |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Linear, 2D | .038 | .018 | .016 | .013 | .015 | .015 | .005 | .005 |
| Linear, 4D | .099 | .043 | .053 | .039 | .047 | .042 | .012 | .012 |
| Linear, 8D | .264 | .174 | .188 | .161 | .171 | .158 | .039 | .039 |
| Linear, 16D | .460 | .410 | .400 | .375 | .386 | .376 | .224 | .224 |
| Linear, 8D impulse noise | .434 | .655 | .273 | .276 | .288 | .279 | .815 | .261 |
| Linear, 8D input-dependent noise | .272 | .222 | .213 | .191 | .196 | .189 | .132 | .121 |
| Quadratic with supplied features | .241 | .172 | .172 | .155 | .163 | .155 | .048 | .048 |
| Quadratic with supplied features and impulse noise | .445 | .878 | .260 | .276 | .292 | .288 | .904 | .310 |
| Same quadratic queries, raw inputs only | .869 | 1.063 | .975 | 1.060 | .966 | .960 | 1.208 | 1.012 |

Quadratic coefficients multiply linear terms and squared terms supplied in the feature map. The raw-input diagnostic removes the squared terms from the same observations and queries at evaluation. Absolute performance deteriorates sharply, so the results with supplied features measure learning within an available representation. Under impulse noise, the frozen clean-trained donor does worse than the scalar baseline. Robust direct training or Huber handles that change more effectively.

The modular arm beats direct target training in all four dimension panels, and ordinary pretraining beats the modular arm in all four at the same source and target budgets. At 8D, modular transfer beat ordinary pretraining on 222/576 paired tasks and lost on 354. Among the adapted arms, comparing module transfer with the full-source warm start further isolates the effect of retaining the host gains. The module transfer costs 13,824 training episodes on first use, versus 2,304 for direct target training. With a cached donor it still uses 2,304 target episodes. In the local 8D run, median training time was 3.30 seconds for the coordinate donor, 2.52 for polynomial pretraining and 0.72 for modular adaptation, versus 0.60 for direct target fitting and 0.58 for fitting after ordinary pretraining. These wall times describe the small CPU runs and do not account for a larger deployment. The pilot establishes portability across dimensions and favors ordinary pretraining as the cost-and-accuracy comparator.

## Stitch independently trained update architectures

A coordinate updater and a polynomial updater were trained independently. The target task expresses the same eight-dimensional observations in a fresh rotated basis. A Procrustes stitch fits the basis from paired *unlabeled* observations and transports the observation, Gram matrix and returned update. The direct recipient receives the same noisy B-stage data as the donor in the equal-exposure control.

| Updater and basis treatment | MSE at 16 examples |
| --- | ---: |
| Polynomial recipient, clean pretraining only | .5693 |
| Polynomial recipient, same B training as donor | .2586 |
| Coordinate donor, unstitched | .2758 |
| Coordinate donor, 4 paired anchors | .2757 |
| Coordinate donor, 8 paired anchors | .2721 |
| Coordinate donor, 32 paired anchors | .2721 |
| Coordinate donor, 32 shuffled anchors | .2768 |
| Coordinate donor, known basis | .2721 |

The 8-anchor stitch matches the known basis in this noise-free coordinate calibration. It improves on direct transplantation for 426 of 768 paired tasks and worsens it for 342. The source already handles most of the rotation, and its gain from stitching is small. A target architecture trained directly on the same B stream reaches lower error. This is a cross-architecture transfer through a declared interface with an orthogonal calibration, and leaves more general model interchange open.

## Sequential acquisition and retention

All paths start with the same clean four-dimensional learner at stage A. Stage B introduces eight-dimensional linear learning under impulse noise. Stage C introduces a quadratic model with a supplied feature map. The B paths use 144 batches. Extra generic pretraining uses 144 batches from A as an equal-compute control. All paths then use 72 total batches in the C phase. For sequential replay, every fourth C-phase batch is from B, leaving 54 C batches and 18 B batches. The pure C paths see identical C examples per update. Tests use 192 tasks per family per lineage.

| Initialization at the C phase | C MSE at 0 updates | C at 8 | C at 24 | C at 72 | A retained at 72 | B retained at 72 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Common A initialization | .175 | .169 | .164 | .164 | .046 | .516 |
| Extra generic A pretraining | .179 | .165 | .163 | .163 | .050 | .489 |
| Sequential B then C | .203 | .187 | .172 | .165 | .045 | .436 |
| Transfer only the B update core | .199 | .184 | .171 | .165 | .047 | .434 |
| Sequential with B replay | .203 | .182 | .175 | .169 | .048 | .324 |

The standalone B checkpoint begins the C phase at B MSE .298. Acquisition of B costs C performance early and approximately converges to the common checkpoint by 72 updates. B replay reduces B forgetting, with a small cost to C. This particular task order gives no evidence of compounding. It separates forward learning from accumulated retention.

## Recurrent expert routing

A clean-noise specialist and an impulse-noise specialist use the same recurrent state interface. A gate reads only the running mean of past absolute residuals to allocate the next update. Soft composition evaluates both modules and mixes their updates. Hard selection calls only the chosen module for each task and observation. The controls include a fixed mixture, a domain-informed selector, and two generalists trained on the exact pooled source episodes used by the experts. The gate sees 4,608 additional mixture episodes beyond the experts' combined 23,040 source episodes.

| Update strategy | Clean | Impulse | Input-dependent |
| --- | ---: | ---: | ---: |
| Clean specialist | .161 | .520 | .190 |
| Robust specialist | .194 | .264 | .217 |
| Pooled generalist, global gains | .180 | .273 | .204 |
| Pooled generalist, coordinate gains | .175 | .269 | .199 |
| Fixed 50/50 mixture | .171 | .336 | .195 |
| Learned soft mixture | .185 | .275 | .208 |
| Learned hard selection | .193 | .277 | .214 |
| Domain-informed specialist | .161 | .264 | .190 |
| Analytic ridge | .036 | .749 | .134 |
| Huber fit | .036 | .294 | .122 |

The learned gate improves on the fixed mixture under impulse noise and gives up accuracy on clean and input-dependent noise. Both learned selectors trail the same-data coordinate generalist in all three panels. Gate fitting took a median of 1.14 seconds. For 192 impulse tasks, median forward times were 5.96 ms for the coordinate generalist, 7.73 ms for hard selection and 11.71 ms for soft composition. The router maintains residual history and performs genuine conditional selection. On this mixture, its calibration and execution carry extra cost with no corresponding improvement over the pooled learner.

## Distributed evidence access in Qwen

The replay blocked query-side attention to example tokens on the same 16 two-shot arithmetic cases. Each recovery arm permits only specified evidence tokens, attention heads, or sets of layers. In the token arms, examples can still attend backward to preceding tokens, so permitting access to example two can include information it already absorbed from example one. Attention uses the original scaled dot product backend. A separate eager float16 check produced nonfinite logits even on intact prompts and was discarded.

| Evidence access restored | Correct preference | Mean margin, nats | Paired gains / losses versus blocked |
| --- | ---: | ---: | ---: |
| Blocked | 11/16 | .346 | — |
| All paths | 15/16 | 1.849 | 4 / 0 |
| First example | 13/16 | 1.424 | 3 / 1 |
| Second example | 12/16 | 1.378 | 2 / 1 |
| Even-indexed heads across layers | 8/16 | .771 | 2 / 5 |
| Odd-indexed heads across layers | 13/16 | 1.251 | 5 / 3 |
| Layers 1–7 | 11/16 | .768 | 3 / 3 |
| Layers 8–14 | 9/16 | .321 | 2 / 4 |
| Layers 15–21 | 13/16 | 2.364 | 4 / 2 |
| Layers 22–28 | 12/16 | .945 | 2 / 1 |

Intact inputs scored 15/16 at 1.850 nats. Restoring the third layer group gives the largest mean margin, while recovering only 13 of 16 correct preferences. This localizes a consequential set of evidence pathways under intervention, with an open question about which heads inside those layers matter. Restoring evidence access tests the recipient's own computation.

## Reproduce

```sh
.venv/bin/python -m atlas.glass.update_generalization
.venv/bin/python -m atlas.glass.update_sequence
runs/emergence/theta-env/bin/python -m atlas.glass.qwen_pathways
```

The Qwen replay uses the prior unary evidence-transfer ledger and the pinned Qwen2.5-Math checkpoint. The local ledgers contain the per-task curves, calibration and training times, and paired Qwen scores. Dimension and noise results (`runs/glass/update-generalization.json`) · Stitching, curriculum and routing (`runs/glass/update-sequence.json`) · Qwen pathways (`runs/glass/qwen-pathways.json`) · [Prior update-operator experiment](update-transplantation.md)
