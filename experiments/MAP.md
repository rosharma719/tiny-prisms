# Map

Tiny Prisms asks whether a reasoning computation, once a model has learned it, can be lifted out and reused by another model instead of being relearned from scratch. These are the experiments in the order they ran, each with a short account of what was tried and what came of it. The threads connect each experiment to the earlier ones it builds on.

<!-- This file is the source for the website's map. Keep its shape: a `##` heading per phase, a `###` heading per experiment, then the `Report` / `Builds on` / `Status` line, then the blurb paragraphs. -->

## 01 · Controlled transfer

Small models on synthetic tasks with exact answers, small enough to train on a laptop CPU. Each stage pushes one step further: find a computation, move it into another network, then try to make that move cheap.

### Stage 1 · Binding and grid fixtures
Report: [stage-01](01-controlled-transfer/stage-01.md)

The first question was the simplest one that could fail: can we find where a small network does a lookup? Three tiny architectures learned key–value recall, where a sequence lists pairs and then asks for one key's value. The test included sequences twice as long as anything seen in training.

The transformer and a set-based MLP both generalized perfectly to the longer sequences; the GRU never got there. More importantly, editing the transformer's internal state switched its answer in a predictable way, which meant the lookup lived somewhere we could point at. That made it a candidate for moving.

### Stage 2 · Computational transplantation
Report: [stage-02](01-controlled-transfer/stage-02.md) · Builds on: [stage-01](01-controlled-transfer/stage-01.md)

With a lookup located, Stage 2 tried to hand it to another model. Adapters translated one architecture's internal state into the other's, and a frozen binding module was implanted into a fresh transformer learning a harder lookup-and-substitute task.

The implant worked: the host reached the target using 22.8% of the compute it needed from scratch, even after paying for training the specialist. Converting a specialist into a different architecture step by step also worked, but cost more than just training the target directly. Reuse looked promising; translation was expensive.

### Stage 3 · Demonstration-only composition
Report: [stage-03](01-controlled-transfer/stage-03.md) · Builds on: [stage-02](01-controlled-transfer/stage-02.md), [stage-01](01-controlled-transfer/stage-01.md)

If single skills can be moved, can a library of them be combined? Five frozen specialists (lookup, matching, comparison, constraint filtering and grid transformation) were chained by a controller that only saw a handful of input–output demonstrations, never the rule itself.

The library inferred held-out two-step rules 99.22% of the time and three-step rules 97.92%, beating a shared transformer given the same views. But when a demonstration needed an operation outside the library, it did no better than chance. Composition was cheap; inventing a new primitive was not.

### Stage 4 · Concept formation
Report: [stage-04](01-controlled-transfer/stage-04.md) · Builds on: [stage-03](01-controlled-transfer/stage-03.md)

Stage 3's failure raised the obvious next question: can a network form a genuinely new concept from a few examples? Here the concept was grouping the nodes of a graph into equivalence classes, shown through eight labelled demonstrations.

None of the neural models got there. The best reached 68.67% on pairwise judgments and never produced an exact grouping on larger graphs. A symbolic solver with a fixed-point operator recovered every grouping from one example, and a supervised model learned it given plenty of labels. The gap is between learning a function with labels and discovering one from a few cases.

### Stage 5 · Mathematical transfer
Report: [stage-05](01-controlled-transfer/stage-05.md) · Builds on: [stage-02](01-controlled-transfer/stage-02.md)

Back to transfer, now with algebra. A 2,507-parameter specialist that solves modular equations had to pass its skill to a larger transformer that started near chance. Four routes were compared: implanting the specialist, distilling it, converting it, and editing weights directly.

Frozen implantation transferred the skill every time. Distillation, given enough training, folded it into the host's own weights in two of three runs without hurting what the host already knew. The more elaborate conversion and weight-editing methods were neither cheaper nor more reliable.

### Stage 6 · Shared ancestry
Report: [stage-06](01-controlled-transfer/stage-06.md) · Builds on: [stage-05](01-controlled-transfer/stage-05.md)

Copying weight changes from one model to another only makes sense if the two models still speak the same internal language. Stage 6 started donor and host from a common pretrained scaffold, let them train apart, then added the donor's learned change to the host.

Right after the split, the transfer worked. After the host had trained on its own for a while, a plain copy stopped working, but replacing the shared early layers recovered two transfers. In one case that was cheaper than fine-tuning. Shared ancestry buys compatibility, and it fades as the models diverge.

### Stage 7 · Transport after divergence
Report: [stage-07](01-controlled-transfer/stage-07.md) · Builds on: [stage-06](01-controlled-transfer/stage-06.md)

Stage 7 tried harder to carry a skill across that divergence. Five methods attempted to line up the donor's change with the host's drifted weights, using permutations, activation alignment, curvature weighting and Jacobian transport.

None added a single success. Ordinary fine-tuning passed in 9 of 9 trials, prefix replacement in 2 of 9, and the median cost of transport, failures included, was more than twice that of fine-tuning. The honest summary is that plain training won.

### Stage 8 · Multi-scale training
Report: [stage-08](01-controlled-transfer/stage-08.md) · Builds on: [stage-07](01-controlled-transfer/stage-07.md), [stage-06](01-controlled-transfer/stage-06.md)

If moving skills between separate models is hard, maybe one model can train at several sizes at once and share what the small version learns. Stage 8 compared growing a network, consolidating a narrow core into a wide one, and enforcing consistency across widths.

Consolidation and consistency both roughly halved the compute of full fine-tuning. But simply training the narrow model and stopping there was cheapest of all. The task never demanded the extra width, so there was nothing for the large model to add.

### Stage 9 · Capacity qualification
Report: [stage-09](01-controlled-transfer/stage-09.md) · Builds on: [stage-08](01-controlled-transfer/stage-08.md)

Every comparison so far had the same hole: no task that a big model could do and a small one could not. Stage 9 built one on purpose, guarded proofs where every step must hold for the same algebraic witness, and checked that it separated the two sizes before running any transfer.

It did not qualify. The wide model failed on raw equations, and once a frozen specialist supplied the witnesses, narrow and wide models both passed. The planned small-to-large experiment stayed untested, and this closed the first phase.

## 02 · Learning dynamics

A step back from transfer to watch how abilities appear during training, with the decision rules written down before any results came in.

### Extended capacity
Report: [extended-capacity](02-learning-dynamics/extended-capacity.md) · Builds on: [stage-09](01-controlled-transfer/stage-09.md)

Stage 9's wide model might have failed simply because it stopped training too early. This experiment reran it for much longer under a preregistered protocol, and gave the narrow model a fair chance with tuned learning rates and fresh seeds.

With 50,000 updates the wide model passed in all three seeds. The narrow model never sustained a pass, even at 100,000 updates. That is the first candidate capacity gap in the program: a task the larger model learns and the smaller one does not. A released weight-space model, Theta, also preserved part of the learned behaviour when reconstructing checkpoints.

### Forecasting acquisition
Report: [acquisition-forecasting](02-learning-dynamics/acquisition-forecasting.md) · Builds on: [extended-capacity](02-learning-dynamics/extended-capacity.md)

If a capability appears suddenly, can you see it coming? A frozen forecasting pipeline tried to predict whether and when a run would acquire the skill, using ordinary training curves, mechanistic features, and Theta's embedding of the weights.

The positive control, modular addition, failed its own timing test, so the timing results are inconclusive rather than negative. Theta's embeddings did not improve the forecasts under this protocol. Predicting the moment of acquisition remains open.

## 03 · Pretrained reasoners

The move from toy models to released checkpoints: an ARC puzzle solver as the donor and small language models as recipients, with careful records of what each model may already have seen.

### Donor replay and provenance
Report: [donor-replay](03-pretrained-reasoners/donor-replay.md) · Builds on: [stage-09](01-controlled-transfer/stage-09.md)

Before transferring anything from a real reasoning model, it had to run locally and its training data had to be understood. This sprint verified released ARC solvers (TRM and mdlARC), Theta and SmolLM2 on a 16 GB laptop, and audited mdlARC's training archive.

Everything ran. The audit, though, found every public ARC-AGI-2 evaluation family inside mdlARC's training materials, so a score on that set would measure memory as much as reasoning. Any headline result needs a holdout the donor has never seen.

### mdlARC to SmolLM2
Report: [smollm2-transfer](03-pretrained-reasoners/smollm2-transfer.md) · Builds on: [donor-replay](03-pretrained-reasoners/donor-replay.md)

The first real transfer pilot aligned SmolLM2-135M to mdlARC's internal recurrent states on screened ARC-Mini puzzles, against direct fine-tuning and a random-donor control. The donor itself solved 69% of these puzzles.

Both the aligned recipient and the directly fine-tuned one solved 0 of 43 held-out cases. The recipient could not yet do the task by any route, so there was nothing for the donor to improve on. The bottleneck was the recipient.

### Recipient qualification and recurrence
Report: [recipient-and-recurrence](03-pretrained-reasoners/recipient-and-recurrence.md) · Builds on: [smollm2-transfer](03-pretrained-reasoners/smollm2-transfer.md)

This sprint pulled apart what the recipient was actually learning: memorizing the fitting set, learning the output format, recognizing answers, or generalizing. It also probed how mdlARC's recurrence responds when its demonstrations are edited.

A stronger adapter memorized 31 of 32 fitting examples and learned the format, with only a small gain on held-out answers. On the donor side, edits to the demonstrations moved its predictions through the recurrent trajectory, which marked that trajectory as a place to intervene.

### Language-native induction
Report: [language-induction](03-pretrained-reasoners/language-induction.md) · Builds on: [recipient-and-recurrence](03-pretrained-reasoners/recipient-and-recurrence.md)

Two threads ran in parallel. One asked whether language models could learn to infer rules from examples in text, using released procedural pretraining tasks, and whether weight differences between matched math checkpoints could be reused. The other varied the donor's rule and answer independently in an ARC factorial.

The language models stayed below the bar for follow-up experiments. In mdlARC, a late patch of the full recurrent state made a new scene follow the donor's rule, partially and on a narrow rule family. It was the first causal handle on the donor's rule.

### Causal rule representations
Report: [causal-rule-alignment](03-pretrained-reasoners/causal-rule-alignment.md) · Builds on: [language-induction](03-pretrained-reasoners/language-induction.md)

The partial effect needed confirming. This experiment audited the earlier result, replayed it on fresh scenes, and learned a small subspace meant to carry just the rule.

The full-state patch beat matched noise by 55.7 points on average across rule families. The learned subspace switched all 46 fresh panel scenes in each direction but none of 151 on withheld families, where the full state switched 126. The rule representation is real, and it does not yet generalize across families.

### Rule acquisition from evidence
Report: [rule-acquisition](03-pretrained-reasoners/rule-acquisition.md) · Builds on: [causal-rule-alignment](03-pretrained-reasoners/causal-rule-alignment.md)

Switching a known rule is one thing; helping a model learn from new evidence is another. Here the prompt length was held fixed while informative demonstrations were swapped in, and two intervention methods, ACE and DAS, tried to boost how much the model gained from them.

The interventions touched the use of decisive evidence, but neither beat its own random control. Under conflicting evidence, every arm scored 14 of 24. No intervention that accelerates acquisition survived the controls.

## 04 · Mechanism transfer

Back to controlled settings, now asking the harder question: does a transferred rule or update make the recipient better at its own inputs?

### Matched views
Report: [matched-views](04-mechanism-transfer/matched-views.md) · Builds on: [stage-03](01-controlled-transfer/stage-03.md)

To test transfer between a grid model and a language model, both need the same problem in their own format. Each scene from the Stage 3 grammar was rendered three ways, as a spatial table, an executable expression and controlled English, and a verifier checked that all three agreed.

The benchmark held up: 781 programs, all distinguishable, and a factorial in which the donor's choice of program produced the right recipient answer in every case. The small pretrained language model, though, stayed weak at inducing rules on fresh scenes.

### Controlled causal interchange
Report: [causal-interchange](04-mechanism-transfer/causal-interchange.md) · Builds on: [matched-views](04-mechanism-transfer/matched-views.md)

With matched views in place, a bridge was fitted from a spatial router's internal rule state into an independently trained English router. The test varied the donor's rule and the donor's answer separately, so copying the answer could not pass.

The bridge switched the rule correctly in 184 of 184 qualified evaluations. It is a clean result inside a deliberately narrow setting: five familiar operations and an exposed bottleneck. It shows the idea working where it should.

### External replication
Report: [external-replication](04-mechanism-transfer/external-replication.md) · Builds on: [causal-interchange](04-mechanism-transfer/causal-interchange.md), [stage-03](01-controlled-transfer/stage-03.md)

Results built on in-house code deserve an outside check. This sprint ran released implementations: the Platonic Reasoning alignment, RE-ARC generators, MARC adaptation and TRM, then plugged the external alignment into the Stage 3 factorial.

The Platonic Reasoning replay matched all 42 published outputs, and its alignment switched rule and answer on 62 of 62 controlled cases. The causal-interchange result does not depend on home-grown tooling.

### Evidence use
Report: [evidence-use](04-mechanism-transfer/evidence-use.md) · Builds on: [external-replication](04-mechanism-transfer/external-replication.md), [rule-acquisition](03-pretrained-reasoners/rule-acquisition.md)

The same question as rule acquisition, asked of a language model on arithmetic: as more informative examples arrive, does a donor-derived intervention help Qwen use them better than it does alone?

After the recipient panel was reworked until it qualified, the interventions tied ordinary inference at 82.72% area under the learning curve. A clean tie, and a sign that the gain has to come from somewhere other than this kind of steering.

### Learning updates and native integration
Report: [update-transplantation](04-mechanism-transfer/update-transplantation.md) · Builds on: [causal-interchange](04-mechanism-transfer/causal-interchange.md)

Instead of moving a rule, move the learning itself: a learned update function that tells a model how to adjust from each new example. The recipient keeps its own errors and the transplanted update decides what to do with them.

In a controlled regression setting the transplanted update beat ordinary learning on 1,229 of 1,536 paired tasks. Folding a donor's rule directly into a recipient's weights, by contrast, did no better than fitting those weights directly.

### Portability, routing, and retention
Report: [portability-and-retention](04-mechanism-transfer/portability-and-retention.md) · Builds on: [update-transplantation](04-mechanism-transfer/update-transplantation.md)

If an update function is a reusable part, it should survive a change of host, dimension and noise, and it should help with what comes next. This sprint tested all of that and asked whether a transplant beats simply pretraining on the same source data.

The transplant beat training from scratch in all four dimension settings. Pretraining on the same data beat the transplant in all four. Reuse helps, but in this setting it is not yet better than the ordinary way of using the same data.

## 05 · ARC-to-language graft

The current work: connect a frozen ARC specialist to a pretrained language model and test whether the language model solves puzzles it could not solve before.

### Graft pilot
Report: [pilot](05-arc-graft/pilot.md) · Builds on: [donor-replay](03-pretrained-reasoners/donor-replay.md), [causal-rule-alignment](03-pretrained-reasoners/causal-rule-alignment.md), [portability-and-retention](04-mechanism-transfer/portability-and-retention.md)

The 99.8M-parameter Looped mdlARC was wired into Qwen3-0.6B through a learned projection: the solver's recurrent thoughts become a short prefix the language model reads before writing its own answer grid. Fine-tuning, distillation, a randomized core and a freshly trained recurrent module ran alongside it as baselines.

The graft ran end to end and solved 0 of 10 pilot cases, including with a larger decoding budget. The solver alone solved 7 of 10. The plumbing works; the language model is not yet using what it reads.

### Dynamic grafts
Report: [dynamic-boundaries](05-arc-graft/dynamic-boundaries.md) · Builds on: [pilot](05-arc-graft/pilot.md)

This asked when and where the language model should read the solver: once before answering, or again every few colors while the solver keeps working alongside it, either on its own answer or on the colors Qwen picks. It also replayed the solver with less recurrence in different phases to see where its depth matters.

The solver needed its full depth only while reading the puzzle: deep reading then shallow writing reproduced every answer at 92% of the compute. Reading the solver during generation did not help Qwen. No learned graft solved a case; the gain one arm showed also appeared when it read the wrong puzzle. Adding the solver's own color probabilities helped most, and feeding back Qwen's mistakes undid much of that.

### Operation codes
Report: [operation-transfer](05-arc-graft/operation-transfer.md) · Builds on: [dynamic-boundaries](05-arc-graft/dynamic-boundaries.md)

Instead of passing answers, this tried passing the operation itself. The solver read a puzzle's examples without the test input. A small learned encoder squeezed its recurrent state into eight vectors. A second copy of the solver then got only those vectors and a new test input. A control encoded the examples before any recurrence.

The codes carried something: a code from the right puzzle helped more than one from the wrong puzzle, and codes taken after recurrence carried about twice as much as the pre-recurrence control. But they made at best 4 of 192 held-out answers exact, against 180 when the solver saw the examples directly. They never fitted their own training puzzles, so whether an operation can travel this way is still open: the encoder, the eight-vector capacity, or the place the codes enter could each be at fault.

### Held-out ARC-AGI-2 evaluation
Report: [protocol](05-arc-graft/protocol.md) · Builds on: [pilot](05-arc-graft/pilot.md) · Status: open

The next step is a confirmatory test on ARC-AGI-2 puzzles the donor has provably never seen, comparing the graft against fine-tuning, distillation and a randomized core at matched cost and with the language model's other abilities checked.

The protocol fixes what would count as a capability gain before any of it runs: at least ten points of exact accuracy over the frozen model, with every cost counted. This one hasn't happened yet.

## 06 · Composable faculties

The next phase: test whether learned computations become reusable only when a network is built and trained for it, starting from released benchmarks and networks whose computation is already known.

### Weight-space census
Report: [census](06-composable-faculties/census.md) · Builds on: [protocol](06-composable-faculties/protocol.md), [dynamic-boundaries](05-arc-graft/dynamic-boundaries.md)

Do a network's weights reveal what it computes? Ninety small networks, three seeds each of thirty classical algorithms, were embedded with Theta, a released weight-space model, and compared against simple weight statistics.

Theta found the right algorithm 0% of the time; a network's singular values found it 71% of the time. The reason is specific. Reordering a network's hidden units leaves what it computes exactly unchanged, and this was checked by running all 90 networks. Theta, though, places a reordered copy as far from the original as an unrelated network, so it reads the arbitrary order of the units rather than the function. Aligning networks by their activations gave raw weights 58% retrieval but Theta only 25%. Activations themselves, after eight loops on shared graphs, found the algorithm 92% of the time.

### Revised direction
Report: [direction](06-composable-faculties/direction.md) · Builds on: [census](06-composable-faculties/census.md), [operation-transfer](05-arc-graft/operation-transfer.md) · Status: open

The census and the operation codes failed in the same way: information about a computation was present but not usable as intended. The next phase keeps four goals apart: recognizing that two networks compute the same thing, predicting how a computation will evolve, rebuilding a working copy, and letting another model benefit from it.

It starts by learning the dynamics of computation: a model of another network that observes it, probes it with new inputs, intervenes on its states, and predicts how it responds. Alongside it come a check that a recipient can execute a computation at all, and an oracle test of whether the ARC solver can read any operation code. None of this has run yet.
