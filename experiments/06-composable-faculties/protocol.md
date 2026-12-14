# Composable faculties — Protocol

**Status:** Protocol only. Nothing in this phase has run. The decision rules below are fixed before any result.

## Why this phase

The ARC graft work removed several explanations for its failure and still never showed puzzle-specific transfer. In the [dynamic comparison](../05-arc-graft/dynamic-boundaries.md) the best learned graft beat its wrong-puzzle control by two of 204 cells. The working thesis is narrower now: **a learned faculty may be reusable, but only if the architecture and training objective make it so.** A function compiled into an arbitrary program cannot be lifted out and called elsewhere. A function written behind an interface can be.

This phase moves from transferring answers to transferring operations. It also starts from networks whose computation is already known instead of a large pretrained solver whose mechanisms are not. Established benchmarks supply the evaluation wherever one exists. Our own generators remain, as laboratories for causal experiments that need exact control.

Four things are measured separately:

1. Understanding structures and how they change.
2. Recognizing the same computation in different representations.
3. Extracting a computational capability from a trained network.
4. Speeding up the acquisition of a capability the recipient lacks.

## Assets

Each entry was checked against its source page on 13 December 2026. Nothing has been downloaded, run, or tested on this laptop.

| Asset | What it supplies | Checked facts and caveats |
| --- | --- | --- |
| [CLRS-30](https://github.com/google-deepmind/clrs) and [CLRS-Text](https://github.com/google-deepmind/clrs/tree/master/clrs/_src/clrs_text) | 30 classical algorithms with intermediate execution states (hints), and textual traces of the same algorithms | Apache-2.0. JAX. Needs a separate environment from the PyTorch one. |
| [Cold Attention CLRS-30 zoo](https://huggingface.co/mohsenvand/cold-attention-clrs30) · [code](https://github.com/NeoVand/cold-attention) | 152 trained networks over 30 algorithms, five block types, three seeds, about 150,000 parameters each | Apache-2.0. JAX safetensors. Trained on at most 16 items and tested at 64. |
| [Theta-200M](https://huggingface.co/weightspacelabs/theta-200M) · [embeddings](https://huggingface.co/datasets/weightspacelabs/theta-embeddings) | Weight-space encoder and decoder. 1B and 3B versions exist | MIT. Released reconstruction keeps 37.9% average top-1 on six classifiers against 77.7% for the originals. Already pinned here, with an embedding pipeline and a random-Theta control in `atlas/thetabridge`. |
| [MetaOthello](https://huggingface.co/aviralchawla/metaothello) | Seven GPTs on Othello variants, including a scrambled-vocabulary copy of the classic game and three mixed-game models, with board-state probes | MIT. PyTorch. About 101 MB per checkpoint. Checkpoints at epochs 1, 5, 50, 150 and 250. Game-identity probes are not yet released. |
| [ARC-TGI](https://arxiv.org/abs/2603.05099) | 461 ARC task generators with reasoning-chain templates and Python transformations | CC BY-NC-SA 4.0. The screened ARC-Mini panel used in phase 05 already comes from it. |
| [ARC-Steps](https://huggingface.co/datasets/lbn32/arc-steps) · [TraceViT](https://github.com/LiuBinnan/TraceViT) | About 1.29M procedurally generated ARC records | CC-BY-4.0. Only about 1.06M carry intermediate steps. |
| [TRM verification checkpoints](https://huggingface.co/arcprize/trm_arc_prize_verification) | A second, independently trained ARC reasoner | MIT. Reported 40% ARC-AGI-1 and 6.2% ARC-AGI-2. |
| [Continual-ARC](https://github.com/unifyai/continual-arc) | Recurring task streams with fresh instances, scoring learning, resources and held-out capability | Apache-2.0. An `arc1-smoke` track exists. Its size and any private verification sets were not confirmed. |
| [CURI](https://github.com/facebookresearch/productive_concept_learning), [ARC-GEN](https://github.com/google/arc-gen), [Model Zoos](https://github.com/ModelZoos/ModelZooDataset), [WeightCLIP](https://github.com/HSG-AIML/weightCLIP), [LeWorldModel](https://github.com/lucas-maes/le-wm) | Few-shot compositional concepts, an ARC generator, 50,360 trained classifiers with histories, contrastive weight–data alignment, a 15M-parameter JEPA | CURI's dataset is about 200 GB and its repository is archived. These come in at later stages. |

## Sequence

| Stage | Question | Assets | Scale |
| --- | --- | --- | --- |
| 06A · Weight-space census | Can a network's weights tell us which algorithm it computes, independent of seed and block type? | Cold Attention zoo, Theta-200M | Laptop inference and probe fitting |
| 06B · Structure versus operation | Can state representations be separated from transformation representations across vocabularies, rules and implementations? | MetaOthello, CLRS-30, CLRS-Text | Mostly pretrained inference |
| 06C · Operation codes | Can a code inferred from demonstrations only drive the same operation on a new input, and in another representation? | mdlARC and TRM (Track A); CLRS and our generators (Track B) | Small training |
| 07 · Education transfer | Does an extracted operation help a recipient acquire a withheld algorithm at lower total cost? | CLRS withheld algorithms, Continual-ARC | Small training |
| 08 · Pretrained integration | Does an interface that works on small specialists generalize to mdlARC, TRM, Qwen and interactive tasks? | mdlARC, TRM, Qwen, ARC-AGI-3 | Higher compute |

Each stage starts only after the previous one reports. A learned computational world model (a JEPA over execution traces) and a joint weight–behavior encoder are deferred. They should be built only if 06A and 06B show that weight or activation representations carry algorithmic content in the first place.

## 06A · Weight-space census

### Representations

For each of the 152 Cold Attention networks, compute three embeddings:

- **Weights.** Theta-200M's mean posterior latent over valid weight tokens, the convention already used in `atlas/thetabridge/embed.py`. The control is a randomly initialized Theta of the same architecture.
- **Activations.** Mean-pooled hidden states on a fixed probe set of CLRS inputs, shared by all networks of an algorithm family.
- **Behavior.** The network's predicted execution trace (CLRS hints and outputs) on the same probe set, scored against the reference trace.

Simple baselines run alongside: per-tensor norms and spectra, and parameter count. A learned representation must beat these baselines to count.

### Splits

Split by complete training run, never by checkpoint. The three seeds of each algorithm and block type form one unit. Two held-out conditions are reported separately:

- **Held-out seeds and block types.** Every algorithm appears in training, with some of its seeds and one block type withheld.
- **Held-out algorithms.** Whole algorithms are withheld. This is the only condition that can show generalization beyond recognizing a known label.

Because a network's input and output heads differ by algorithm, a weight encoder could identify the algorithm from its interface alone. Every test is therefore also run on the shared core weights with the algorithm-specific encoders and decoders removed.

### Tests, in order

| Test | Measure | What success would establish |
| --- | --- | --- |
| Retrieval | Top-1 nearest neighbor and mean average precision for same-algorithm networks across seeds and block types | Basic computational alignment |
| Implementation independence | The same retrieval on core weights only, and across block types | That retrieval is not reading the interface or the architecture |
| Generalization prediction | Correlation between embedding-based prediction and accuracy at 64 items | That the representation tracks how well a network generalizes |
| Shared subroutines | Whether algorithms with shared CLRS hint structure (e.g. the sorting family, the shortest-path family) are closer than algorithms without | Structure finer than an algorithm label |
| Interventions | Whether embedding distance predicts the behavioral effect of ablating or swapping a block | Possible causal content |

Using the embeddings to initialize a recipient belongs in stage 07, after this stage has shown that they carry algorithmic content.

### Decision rules

- **Feasibility gate.** Before any test, Theta must encode every Cold Attention network after conversion from JAX. Theta reconstruction must keep at least half of each network's in-distribution accuracy on a 10-network sample, or decoding is ruled out and only embeddings are used.
- **Retrieval passes** if released Theta beats both the random-Theta control and the best simple weight statistic by at least 15 points of top-1 retrieval on held-out seeds and block types, using core weights only. The test is a paired comparison across query networks at the 5% level.
- **Generalization claims** need the same margin on held-out algorithms. Failure there with success on held-out seeds means the representation recognizes trained algorithms but does not describe computation in general. That is reported as a limit, not a failure of the stage.
- **Activations or behavior winning** is a meaningful result in its own right. If activation embeddings pass and weight embeddings do not, phase 07 uses activations.

### First run, fixed before any Theta embedding was computed

The first run (`atlas/census/`) is the weights arm only, with retrieval as plain nearest neighbor, so there is no fitted probe to split. It departs from the plan above as follows.

- **Networks.** 149 of the 152 networks are used: 90 census (30 algorithms × 3 seeds), 32 compare_first, 18 pair_numbers and 9 cold. The three census_bilinear networks are excluded because their core has a different shape. The core is the 13 tensors of the looped block. The 11 of those that compare_first shares are used across block types.
- **Strong baseline.** A dry run with random stand-ins for Theta measured the baselines first. Singular-value spectra of the core reach 71% top-1 within the census, where chance is 2%. The 15-point gate therefore requires Theta to reach about 86%.
- **Seed confound.** Seeds share an initialization across algorithms. In raw weights, every network's nearest neighbor has the same seed and a different algorithm. A secondary protocol subtracts each method's per-seed mean before comparison. It is applied identically to every method and is reported next to the primary protocol, which the gate uses.
- **Generalization.** Leave-one-algorithm-out ridge regression on 10 principal components predicts each network's released test score. This replaces accuracy at 64 items, which the zoo does not ship. Held-out-algorithm retrieval is not defined for nearest neighbor, so this regression is the only held-out-algorithm test.
- **Shared subroutines.** These are tested with the CLRS paper's eight categories. The statistic is an AUC over per-algorithm mean embeddings, with 10,000 label permutations.
- **Not run yet.** The decoding feasibility gate, activation and behavior embeddings, and interventions.

## 06B · Structure versus operation

MetaOthello varies the rules and the vocabulary independently. The classic game and its scrambled-vocabulary copy share every rule. NoMidFlip and DelFlank change the transition rules while keeping the board structure.

Fit board-state probes and transition probes separately. A transition probe predicts the board change caused by a move, given the board before it. The questions are:

- Do board-state representations align between the classic and scrambled models, after a learned linear map, better than between models with different rules?
- Do transition representations separate the rule variants while board representations do not?
- Across the five training checkpoints, when does each representation become decodable, and does it coincide with a change in loss or accuracy?

CLRS gives the same question for algorithms: shared state (an array, a graph) versus different operations on it. CLRS-Text gives a second representation of each trace.

Pass condition: transition probes separate rule variants that state probes cannot distinguish, on held-out games, in at least two of the three rule-changed models. The decision rules are fixed with the 06A report, because they depend on probe accuracies only measured there.

## 06C · Operation codes

The operation-code assay asks whether a transformation inferred from demonstrations alone can be applied to an input the donor never saw. The donor reads demonstrations with the query withheld. A learned encoder compresses its states into a few vectors. The recipient applies them to a new query with no demonstrations.

- **Track A (mdlARC, TRM).** A first mdlARC version runs on ARC-AGI-2 training tasks in this sprint (see the phase 05 operation-code report). Phase 03 already showed that full late-state patches move reflection and quarter-turn rules between scenes with different inputs, and that a learned rank-128 subspace generalized within panel selection but not to other rule families.
- **Track B (designed interoperability).** Train small specialists on CLRS algorithms and our own generators across equivalent views: grid, sequence, text. The operation code computed from one view's demonstrations must solve a query in another view. Compare three specialists with the same parameter count: one trained on a single view, one on several views, and one on several views with codes swapped across views during training. The swap objective is the deliberate interoperability intervention.

Controls for every code: a code from a different operation, no code, and the recipient given the demonstrations directly. For mdlARC there is a fourth control: the same encoder reading the prelude output (exit 0), which holds the demonstrations in context before any recurrence. A code counts as carrying an operation only if it beats exit 0. Otherwise the encoder has learned to compress demonstrations, and the recurrence adds nothing to it.

Pass condition: a matched code beats both the wrong-operation code and no code by at least 20 points of exact accuracy on held-out operations, paired across at least 30 operations at the 5% level. For Track B the swap-trained specialist must also beat the multi-view specialist without swaps on cross-view transfer. If it does not, this objective does not produce interoperability, and Track B stops there.

## 07 · Education transfer

A recipient learns a withheld CLRS algorithm, or a Continual-ARC stream, with and without access to an extracted operation. Compare against training from scratch, distillation from the specialist, and a shuffled-operation control. Report compute to a fixed criterion, with the specialist's own training charged in full, as in [stage 2](../01-controlled-transfer/stage-02.md). Continual-ARC's own scoring measures first-exposure accuracy, learning rate, retention, held-out families and feedback use. Integrate its `arc1-smoke` track before any expensive run.

Pass condition: the transferred operation reaches criterion at no more than half the scratch compute, counting every cost, and beats the shuffled control on held-out families.

## What would change the plan

- If 06A finds no algorithmic content in weights or activations beyond simple statistics, the weight-space branch stops. Stage 07 uses behavioral or activation interfaces only.
- If the operation-code assay fails on both tracks, transfer of operations is not supported at this scale, and the next step is architectural, not another adapter.
- If Track B's swap objective works and Track A does not, the thesis is supported in its narrow form: interoperability has to be trained for.
