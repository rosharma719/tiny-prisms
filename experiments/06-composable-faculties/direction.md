# Revised direction: learn the dynamics of computation first

The [weight-space census](census.md) and the [ARC operation codes](../05-arc-graft/operation-transfer.md) change what this phase pursues. In both cases, information about a computation was present but could not be used in the intended way.

- **Theta.** Released Theta can reconstruct a network that still executes BFS. Yet its pooled latents place a reordered copy of a network as far from the original as an unrelated network.
- **ARC codes.** The operation codes carried task-specific information: the loss with a matched code was lower than with a wrong-task code. Even so, another mdlARC invocation could not execute from them.

## Four objectives, measured separately

| Objective | Question | Measured by |
| --- | --- | --- |
| Identification | Do two networks compute the same thing? | Retrieval and recognition of copies under verified symmetries, against independent functional and causal measures |
| Prediction | How will a computation evolve under new inputs or interventions? | Withheld activations, future states, outputs and intervention responses |
| Execution | Can a working implementation be rebuilt? | Teacher agreement, gold accuracy, exact whole cases and intermediate trajectories, from free rollouts |
| Integration | Can an existing model benefit from the computation? | Capability gain in a recipient at matched cost, with its other abilities checked |

Progress on one is not evidence for another. The census shows identification can fail where reconstruction (execution) partly succeeds. The ARC codes show information relevant to prediction without execution.

## The recurring gap

| Experiment | What was present | What was missing |
| --- | --- | --- |
| Theta census | Weights that reconstruct the network | A representation invariant to implementation details |
| Weight–process fusion ([CLRS study](../process-reconstruction/clrs-discovery.md)) | Complete checkpoints and activations | Access that preserves connectivity and correspondence |
| CLRS recipient | Teacher traces | Enough recurrent state and expressivity to reproduce them |
| ARC operation codes | Task-specific information in recurrent states | An interface the recipient can read |
| ARC-to-Qwen graft | Donor states that decode exactly | Integration with the recipient's own computation |

A network is treated as a dynamical system. Its weights specify the dynamics, and its activations show them in action. The aim is a learned model of another network: one that can observe its activations, probe it with new inputs, intervene on its states, and predict how it responds. Reconstruction and transfer come after that model works. Weights are an input to it (structure, connectivity, transition functions, a source of informative probes), not something to compress into one vector first. No faculty taxonomy, operation labels or fixed computational boundaries are supplied.

## Framing: a predictive model of computation

The program can be read as JEPA applied to learned computation. A conventional JEPA learns a world model of physical reality from images or video. Here the world model is of computation, learned from the behavior of neural networks.

| Conventional JEPA | Computational JEPA |
| --- | --- |
| Images or video | Weights, activations, execution traces |
| Physical objects | Computational concepts and structures |
| Physical laws | Learned operations and transformations |
| Motion through space | Evolution of computational states |
| Different camera angles | Functionally equivalent neural implementations |
| Physical interventions | Interventions on neural computation |

The aim is not to reconstruct weights or predict every activation. It is to predict computation in a learned abstract representation and so capture the predictable structure beneath the raw implementation. Beyond prediction, the program adds four steps:

- **Discover** the concepts, structures and operations underlying computation.
- **Intervene** to establish their causal properties.
- **Compose** learned operations into computations not seen before.
- **Transfer** those capabilities to other networks.

Theta is a possible source of structural evidence, JEPA is the representation-learning framework, and neural compilation is the downstream application.

This sharpens what the benchmark should test. The primary measure is not whether a BFS network can be reconstructed. It is whether observing BFS, sorting and shortest-path networks yields abstractions that help understand or acquire a different algorithm (the held-out-algorithm split of the dynamics track, and the Acquisition track).

The central hypothesis is that computation has a learnable, transferable latent structure. JEPA is the proposed mechanism for finding it, not the hypothesis. Keeping the two apart keeps the hypothesis falsifiable: a failed JEPA does not refute it, and a working JEPA must still show transfer to count as evidence for it.

## Tracks

| Priority | Track | First experiment | Counts as progress |
| --- | --- | --- | --- |
| P0 | Computational dynamics | On the 90 census networks, predict withheld trajectories (later loops, unseen probe graphs, edited states) from a representation of each network's observed execution. Compare against CKA nearest neighbors, activation alignment, weight statistics and a per-network predictive model trained from scratch. | Lower error on withheld trajectories and intervention responses than every baseline, on held-out networks and held-out algorithms |
| P0 | Recipient qualification | Continue the continuous-memory CLRS recipient. Establish direct-training fidelity before amortized compilation, then extend to the census population with separate teacher, algorithm, source-architecture and recipient-architecture holdouts. | Exact whole cases and active-intervention fidelity from direct training, before any compiler is trained |
| P0 | ARC communication oracle | Optimize per-task continuous codes directly, with no encoder. Test them on unseen queries of the same task. Sweep capacity, and compare input-embedding injection, deeper injection and persistent cross-attention memory. Evaluate both teacher-forced and in free generation. | An interface that supports unseen queries under ideal extraction; only then train an extractor |
| P1 | Causal similarity | Does activation similarity predict matched intervention effects, for example editing the same pair state at loop 4 and comparing responses? | Intervention-response similarity tracks activation similarity beyond what input similarity explains |
| P1 | Good views | Verified coupled permutations are positive views. Candidate views (consistent node relabelings, alternative implementations) are checked by independent probes and intervention responses. | Alignment that improves prediction or transfer, not only latent geometry |
| P1 | Weight evidence | Permutation-equivariant or connectivity-aware weight processing added to the dynamics model. | Better dynamic prediction or causal fidelity than activations alone, at matched compute, with shuffled-checkpoint controls |
| P1 | Structure versus dynamics | MetaOthello ([06B](protocol.md#06b--structure-versus-operation)) and neural RE-ARC. | A representation sensitive to rule changes and invariant to vocabulary changes |
| P2 | Acquisition | Learned representations of computation reduce the cost of learning withheld algorithms. | Compute to criterion, with every cost counted |

## Kept and dropped

- Pooled Theta latents are no longer the default representation of computation. Theta stays as a weight-reconstruction baseline.
- Algorithm retrieval is a sanity check, not a measure of computational understanding.
- Negative results stay in the record with their reports.
- No extensive return to the array tasks.
