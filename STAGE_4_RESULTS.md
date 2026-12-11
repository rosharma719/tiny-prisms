# Stage 4 concept formation

The neural models did not acquire an exact graph partition on the larger graphs from eight demonstrations. The best neural result was **68.67% balanced pair accuracy** and **0% exact partitions**. The symbolic solver recovered every held-out partition from one demonstration using a supplied fixed-point combinator. A separate supervised control learned exact partitions at the training size. Together these results show a gap between learning a partition function with abundant labels and discovering a previously unsupervised abstraction from a few examples. [Experiment plan](STAGE_4_PLAN.md)

## What the models received

The source curriculum taught pairwise attribute equality, one-to-one correspondence, and permutation composition. Equality supervision consisted of individual pair judgments. The other source labels were mappings, and the curriculum did not provide partition targets. Across the three seeds, balanced test accuracy was at least 99.6% on each source task. The meta learners then saw four local relation families, including directed edge queries, two-hop relations, and shared successors. Equivalence closure and the later quotient relation were held out from both phases.

The target task has two candidate evidence slots. Their latent roles change across trials, and the useful slot is fixed within each trial. An acquisition example supplies a complete partition of eight entities. The model sees the raw evidence and attributes, with no target edge labels on query graphs. Each eight-entity example supplies up to 28 distinct unordered pair judgments. Query scenes are independently generated at eight and twelve entities. Evaluation omits the diagonal, balances positive and negative off-diagonal pairs, and scores an exact partition only when every off-diagonal judgment is correct. The model's predictions are evaluated as emitted, with no symmetry or closure postprocessing.

| Representation | Evidence available to the model |
| --- | --- |
| Equality graph | Undirected edges that witness equality, alongside a distractor relation |
| Interchangeable objects | Entity-to-context incidence lists whose overlaps give local evidence for interchangeability |
| Invariant structure | Directed permutation cycles, whose orbits define classes |
| Relational analogy | Tags identifying a correspondence and separate edges on the other side of that correspondence |

The benchmark checks that the first support example rules out direct and bounded two-step explanations in its declared symbolic language. When more than one encoding of the fixed-point rule fits, it must also generalize to independent witness scenes before the support set is accepted. Final query scenes are generated after this check. This certifies identifiability within the audited language. The symbolic solver gets Boolean composition, union, transpose, and generic fixed-point iteration as search tools. The neural models get a relational-attention encoder with a shared intermediate-entity index and learn their updates from the support labels. The two systems differ in the structural prior they receive.

## 4A and 4E. Few-shot acquisition and weight-space updates

Three training seeds, twelve matched trials, and twelve query graphs per trial and size. The table shows eight-demonstration results on the equality graph format. The scratch and conventional head-only conditions use the same eight-update local adaptation protocol as the two meta-trained conditions. Full fine-tuning uses 24 updates to give the entire network a stronger adaptation baseline.

| Method | Balanced accuracy at 8 entities | Balanced accuracy at 12 entities | Exact at 12 entities | Estimated total GFLOPs at 8 demonstrations |
| --- | ---: | ---: | ---: | ---: |
| Scratch encoder, head only | 60.76% | 57.88% | 0% | 0.02 |
| Scratch, full fine-tuning | 74.25% | 66.02% | 0% | 0.97 |
| Primitive-pretrained transformer, head only | 58.04% | 55.51% | 0% | 35.46 |
| Primitive-pretrained transformer, full fine-tuning | 76.55% | 68.67% | 0% | 36.40 |
| Primitive-pretrained transformer with frozen Stage 3 correspondence | 60.53% | 57.26% | 0% | 57.40 |
| Meta-learned head initialization | 65.35% | 60.98% | 0% | 38.94 |
| Meta-learned initialization and per-weight update multipliers | 64.90% | 60.14% | 0% | 38.94 |
| Bounded symbolic search | Abstained | Abstained | — | — |
| Symbolic fixed-point search | 100% | 100% | 100% | — |

The neural threshold was 90% balanced pair accuracy and 50% exact outputs. No neural condition crossed it on any tested acquisition budget. The symbolic fixed-point search crossed it with one demonstration in all four representations and in the quotient task. At eight demonstrations, the learned per-weight updates did not improve graph accuracy over the meta-learned initialization with a fixed update rule. The old-library comparison reuses the Stage 3 correspondence specialist on its original tag interface. Other Stage 3 slots require card fields these tasks do not supply. The estimate charges the full old library’s source training to this control. The symbolic search is counted separately because its Boolean operations are not comparable to the neural matrix FLOP estimate.

## 4B and 4D. Transfer and learning to learn

The transfer comparison gives the same eight prior scenes to each condition. The partition prior sees complete partition targets. The matched local-relation prior sees only direct and two-step relations on those scenes. Both use the same update schedule and receive the same later demonstrations. With eight demonstrations in the new representation, the partition prior’s balanced-accuracy difference relative to the local prior, pooled across objects, orbits, and relational analogy, was **−0.27**, **−0.06**, and **−0.09 percentage points** for the conventional, meta-initialized, and learned-update heads. All three paired 95% bootstrap intervals included zero. Trials and training seeds were resampled separately, with paired conditions kept together within each trial.

For the later quotient task, a directed edge links equivalence classes. The target relation connects all members of the source class to all members of the destination class. Starting from the partition head reduced accuracy versus starting with no earlier graph adaptation by **2.84–5.71 points** across the three head methods at eight later demonstrations. Relative to the matched local prior the changes were small and positive (**0.74–1.19 points**). Carrying the same head through all four representations before the quotient task produced a **0.19–0.36 point** advantage over the matched sequence of local priors. All three intervals for this last comparison included zero. No neural condition recovered the later abstraction at the acquisition threshold.

## Supervised capacity control

This control fixes the useful evidence slot and trains the full model with many labeled partitions. It probes representational capacity and supervised sample efficiency under a known evidence format. It does not test the few-shot latent-slot task.

| Initialization | Labeled graphs to threshold at 8 entities, by seed | Final exact at 8 entities | Final balanced at 12 entities | Final exact at 12 entities |
| --- | --- | ---: | ---: | ---: |
| Scratch | 1,600, 3,200, 3,200 | 100% | 88.94% | 0% |
| Primitive prior | 1,600, 1,600, 800 | 100% | 95.15% | 0% |

Earlier primitive learning halved the mean number of labeled graphs to the threshold in this controlled supervised setting. The mean estimated task-training cost fell from 13.46 to 6.73 billion FLOPs. Including the primitive curriculum raised total estimated compute to 42.16 billion FLOPs. After 4,800 labeled graphs, both models solved eight-entity graphs exactly. The twelve-entity balanced scores hid a failure to return complete exact partitions.

## 4C. Retention after acquiring the partition

In the few-shot head experiment, replay exchanged two of eight new graph demonstrations for stored partition demonstrations. It raised old-task balanced accuracy by 5.53–8.75 points across the three head methods. This score change concerns weak few-shot heads that had yet to learn exact partitions.

A separate continual-learning control started from the supervised model that solved eight-entity partitions exactly. It then trained for 120 quotient updates with either new quotient graphs alone or a 25% rehearsal mix at the same total batch size. The old and new tasks have separate observable input structure. Only the quotient has a directed bridge. The matched local prior saw the same earlier evidence as the partition prior and used the same training budget, with two-step targets. Each test below used 128 fresh eight-entity graphs per concept.

| Prior and subsequent training | Old partition exact before → after | Old partition balanced after | New quotient balanced after |
| --- | ---: | ---: | ---: |
| Primitive prior only | 0% → 0% | 0.18% | 81.73% |
| Matched local prior | 0% → 0% | 25.15% | 66.14% |
| Acquired partition, no replay | 100% → 0% | 33.41% | 60.59% |
| Acquired partition, 25% replay | 100% → 0% | 20.10% | 76.96% |

No branch reached the quotient threshold, and neither branch starting from a successfully acquired partition maintained exact performance. This replay schedule did not consolidate the concept. The stronger supervised prior also failed to accelerate quotient acquisition over the primitive-only baseline at the tested budget.

## Audit of the Stage 3 feature views

| Stage 3 component | Supplied structure |
| --- | --- |
| Binding | The query card contains the association as a one-hot value. The candidate view contains entity positions. |
| Correspondence | The two branches receive the corresponding descriptor fields. The target is equality between the designated left and right tags. |
| Comparison | The query view presents the two scores and the IDs of the two candidate answers. The network learns which candidate to emit from the score relation. |
| Constraint filtering | Query views supply the requested first coordinate and modular sum. Candidates supply the two assignment coordinates. The modular consistency test is learned from labels. |
| Transformation | Query views supply position and a symmetry parameter. Candidate views supply positions. The board geometry and legal symmetries are fixed. |
| Router | The program space consists of ordered sequences over five slots, with a fixed depth bound and a demonstration-consistency objective. Only the oracle receives the generating rule. |

The unmasked dense model saw the full card. The field-matched shared transformer received the same selected views, so the narrower modular advantage survives that particular feature-selection control. Both models still use task-specific representations and a supplied search grammar. The Stage 3 novel-operation split was constructed to be outside that grammar. Its result establishes a boundary on that system’s inductive search and does not establish that a neural model cannot acquire a new concept. The Stage 4 neural inputs supply raw evidence, random tag and color values, diagonal identity, and the intermediate-entity attention structure. They do not supply a connected component label, an inferred evidence-slot selector, or a closure feature.

## Reproduce on CPU

```sh
.venv/bin/python -m atlas.stage4.train
.venv/bin/python -m atlas.stage4.experiment
.venv/bin/python -m atlas.stage4.summarize
.venv/bin/python -m atlas.stage4.capacity
.venv/bin/python -m atlas.stage4.continual
.venv/bin/python -m pytest -q
```

The neural compute estimates include required support encoding and update matrix work, with prior training added to the total. They omit evaluation, elementwise operations, and optimizer work. Timed head-only updates use cached encoder features. Checkpoints, individual trials, paired comparisons, and threshold tables are under `runs/stage4/`. The Stage 2 and Stage 3 source files and results were preserved.
