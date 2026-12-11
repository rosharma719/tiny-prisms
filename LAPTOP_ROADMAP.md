Yes. In fact, I would redesign the research program around **maximizing the amount of scientific uncertainty we can resolve on a laptop before spending money on GPUs.**

Almost all of our core hypotheses concern the nature of learned computation, not model scale. If reasoning mechanisms cannot be transferred, composed or reused in a 100,000-parameter network, we should understand why before trying it in a billion-parameter network.

I would aim to conduct the first five stages entirely locally.

## **1. Revised research roadmap**

| Stage | Research question                                              | Model size | Hardware         |
| ----- | -------------------------------------------------------------- | ---------- | ---------------- |
| 0     | Which architectures learn which computations most efficiently? | 1K–100K    | CPU              |
| 1     | Can we identify learned reasoning mechanisms?                  | 10K–100K   | CPU              |
| 2     | Can we transfer mechanisms between architectures?              | 10K–500K   | CPU              |
| 3     | Can we compose independently trained mechanisms?               | 50K–500K   | CPU / laptop GPU |
| 4     | Does a growing library reduce learning costs?                  | 100K–1M    | Laptop           |
| 5     | Can we learn the geometry of mechanism transfer?               | 100K–2M    | Laptop initially |
| 6     | Do the results scale to realistic reasoning tasks?             | 5M–100M    | Cloud GPU        |
| 7     | Does this improve foundation-model pretraining?                | 100M–1B+   | Cloud GPU        |

The parameter ranges are proposed starting points, not demonstrated minimum requirements. We should increase them only when an experiment is demonstrably capacity-limited.

## **2. Build a miniature universe of reasoning**

We should design problems that are structurally difficult but computationally cheap.

| Reasoning operation    | Initial experimental task               | Input size         |
| ---------------------- | --------------------------------------- | ------------------ |
| Binding                | Associating variables with values       | 4–16 tokens        |
| Abstraction            | Identifying invariant transformations   | 4×4 grids          |
| Relational inference   | Transitive relationships                | 4–16 nodes         |
| Correspondence         | Matching permuted structures            | 4–16 elements      |
| Constraint propagation | Small constraint satisfaction problems  | 4–8 variables      |
| Search                 | Pathfinding and planning                | 5×5 grids          |
| Induction              | Inferring transformations from examples | 3–5 demonstrations |
| Composition            | Unseen combinations of the above        | 2–8 operations     |

All of these admit procedurally generated data, exact solutions and known intermediate computational states.

This gives us effectively unlimited training data and much better interpretability than natural language reasoning tasks.

Importantly, we can make problems harder by increasing their **compositional complexity** rather than their input size.

## **3. Use extremely small architectures**

**Miniature transformer compute calculator**

Hidden dimension

163264128

Number of layers

1248

Training tokens

100K1M10M

Approx. parameters

# **28,672**

Approx. training FLOPs

# **0.17 TFLOPs**

First-order dense transformer estimate using 6ND. Excludes attention-specific overhead and implementation costs; actual runtime must be benchmarked locally.

Our initial architecture zoo would include MLPs, RNNs, GRUs, CNNs, GNNs, transformers, looped transformers and weight-sparse transformers.

Use hidden dimensions of 16–64 wherever possible.

Small models have another advantage: we can inspect individual weight matrices, exhaustively ablate neurons and sometimes directly recover the learned algorithm.

## **4. What each laptop experiment establishes**

### **Experiment A — Architecture–computation atlas**

Train every architecture on every primitive.

Record sample efficiency, compute to convergence, length generalization, robustness and interpretability.

The resulting dataset becomes our first research asset: an empirical map of which architectures are conducive to which kinds of reasoning.

### **Experiment B — Miniature NoT**

Take successful specialists and progressively convert them into a common target architecture.

Compare against ordinary distillation, training from scratch and random-guide conversion.

We want to establish whether we can standardize learned computations without destroying their generalization properties.

### **Experiment C — Neural linking**

Freeze independently trained components and learn tiny interfaces between them.

Initially, these interfaces can be simple linear maps. We do not need Theta yet.

Test whether a model can learn to compose existing mechanisms faster than it can learn those same computations from scratch.

### **Experiment D — Cumulative learning**

Train models on increasingly complex compositions, then consolidate successful computations into new reusable modules.

Compare against conventional continual training.

This is probably our most important laptop experiment.

Proposed controlled experiment

Round 1

A

B

C

Learn elementary computations

Round 2

AB

BC

Learn compositions

Round 3

ABC

ABCA

Reuse previous compositions

Round 4

Novel programs

Test increasingly complex reasoning

Measure whether acquiring new reasoning capabilities becomes progressively cheaper relative to the baselines, controlling for task complexity and including the cost of constructing the library.

## **5. Build a miniature Theta ourselves**

I would postpone using the actual Theta models until we understand what we need from weight-space learning.

Our previous experiments will naturally generate a corpus of trained networks.

| Dataset component             | Proposed initial target |
| ----------------------------- | ----------------------- |
| Reasoning primitives          | 8                       |
| Architectures                 | 6                       |
| Random seeds                  | 10                      |
| Trained networks              | 480                     |
| Saved checkpoints per network | 20                      |
| Total checkpoints             | 9,600                   |

From this corpus, we can test increasingly sophisticated approaches to weight-space geometry:

| Method            | Question                                                       |
| ----------------- | -------------------------------------------------------------- |
| PCA               | Is there useful linear structure?                              |
| SVD               | Are computational updates low-rank?                            |
| Weight alignment  | How much variation is due to parameter symmetries?             |
| Task arithmetic   | Can we combine learned capabilities?                           |
| Small autoencoder | Is nonlinear weight geometry useful?                           |
| Hypernetwork      | Can we generate effective integration parameters?              |
| Miniature Theta   | Does contextual weight modeling outperform simpler approaches? |

The important thing is that **we generate the weight-space dataset as a byproduct of the scientific experiments we already need to run.**

We should not spend compute training a sophisticated weight-space model until simpler methods establish that the geometry is exploitable.

## **6. Engineering for cheap experimentation**

| Component           | Implementation                              |
| ------------------- | ------------------------------------------- |
| Training            | PyTorch, CPU-first, optional Apple MPS      |
| Data                | Procedural generation, vectorized NumPy     |
| Storage             | Safetensors, Parquet                        |
| Experiment tracking | SQLite                                      |
| Interpretability    | PyTorch hooks and custom intervention tools |
| Configuration       | YAML                                        |
| Testing             | Pytest                                      |
| GPU portability     | Device-independent training code            |

Every experiment should support deterministic replay, checkpoint resumption, automatic compute accounting and multiple seeds.

I would use successive halving for hyperparameter search: run many configurations briefly, discard poor performers and continue only the promising ones. For scientific comparisons, retain properly tuned baselines and independent evaluation seeds.

## **7. When we authorize GPU spending**

| Gate                 | Evidence required                                        |
| -------------------- | -------------------------------------------------------- |
| GPU allocation 1     | Reliable computational transplantation                   |
| GPU allocation 2     | Superior held-out compositional generalization           |
| GPU allocation 3     | Evidence of cumulative learning efficiency               |
| GPU allocation 4     | Learned weight geometry outperforms ordinary integration |
| Large-scale training | Benefits persist across multiple model sizes             |

We should benchmark actual laptop throughput before assigning precise runtime budgets. The program is deliberately designed to avoid requiring large-scale training to discover whether an idea fundamentally works.

## **8. What I would prioritize**

Reasoning task generator

Essential

Architecture–computation atlas

Essential

Computational transplantation

Essential

Compositional pretraining

Essential

Mechanistic interpretability

High

Cumulative learning

High

Weight-space learning

Conditional

Foundation-model scaling

Deferred

I particularly like the architecture–computation atlas as a starting point because it simultaneously generates scientific results, pretrained specialists, training trajectories, interpretability targets and a weight-space dataset.

Everything we do subsequently builds on it.

**The ideal outcome is that GPU scaling becomes a confirmation of a theory we have already developed experimentally, rather than an expensive search for one.**