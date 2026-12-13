# **Research program: Compositional Pretraining for General Reasoning**

**[Through the Glass](THROUGH_THE_GLASS.md)** is the active research program. It tests whether reasoning computations can be learned in small specialists, transferred across representations, and reused to lower the cost of learning new capabilities.

**Current experiment** is [language-native acquisition and evidence use](GLASS_H3_RESULTS.md), following [external replication](GLASS_EXTERNAL_RESULTS.md) and [controlled causal interchange](GLASS_02_RESULTS.md). The preceding [Iteration 6 results](ITERATION_6_RESULTS.md) cover evidence acquisition, cross-family transfer, and inference budgets. See the [Iteration 6 protocol](ITERATION_6_PLAN.md), [Iteration 5 results](ITERATION_5_RESULTS.md), and [pinned assets](configs/iteration3_assets.json).

The [laptop-first roadmap](LAPTOP_ROADMAP.md) sets the initial experimental order. The [local pilot](#local-pilot) covers the first architecture comparison, causal probes, and procedural grid benchmark. The [Stage 2 results](STAGE_2_RESULTS.md) cover alignment, conversion, and implantation. The [Stage 3 results](STAGE_3_RESULTS.md) cover demonstration-only composition and the measured cost of reusing specialists across tasks. The [Stage 4 results](STAGE_4_RESULTS.md) test concept acquisition, transfer, and retention and audit the Stage 3 feature views. The [revised Stage 5 results](STAGE_5_RESULTS.md) test whether a transformer can acquire an algebra specialist's capability in its own weights. The [Stage 6 results](STAGE_6_RESULTS.md) test shared ancestry and nested weight transfer. The [Stage 7 results](STAGE_7_RESULTS.md) compare capability transport after divergence and test pretraining objectives for receptive hosts. The [Stage 8 results](STAGE_8_RESULTS.md) compare growth and nested training against full-model fine-tuning at matched mathematical accuracy and retention. The [final capacity diagnostic](STAGE_9_RESULTS.md) tests algebraically guarded proofs and records the close of this research iteration. The [extended Stage 9 diagnostic](STAGE_9_EXTENDED_RESULTS.md) shows that the original failure came from insufficient training, and finds a candidate width gap. [Iteration 2](ITERATION_2_PLAN.md) studies how reasoning is acquired.

**Central objective:** Develop a training paradigm in which neural networks acquire increasingly sophisticated reasoning capabilities by reusing, integrating and composing previously learned computations.

The ultimate goal is to reduce the cost of training reasoning-capable foundation models, while improving their ability to generalize to genuinely unfamiliar problems.

The central hypothesis is that **learned computation should be a reusable asset, rather than something that must be rediscovered during every pretraining run.**

## **1. Research hypotheses**

| ID | Hypothesis                                                                        | Implication                                            |
| -- | --------------------------------------------------------------------------------- | ------------------------------------------------------ |
| H1 | Reasoning mechanisms are transferable between architectures.                      | Separates learning a computation from deploying it.    |
| H2 | Independently learned mechanisms can be integrated into a larger network cheaply. | Enables modular pretraining.                           |
| H3 | Integrated mechanisms improve systematic generalization.                          | Enables reasoning beyond the training distribution.    |
| H4 | Weight-space learning can accelerate mechanism integration.                       | Enables automated adaptation of neural components.     |
| H5 | Composed mechanisms can themselves become reusable primitives.                    | Enables cumulative, increasingly efficient learning.   |
| H6 | These benefits persist as model and task complexity increase.                     | Establishes relevance to foundation-model pretraining. |

H5 is the most ambitious hypothesis. H2 and H3 are the most important initial ones to validate.

## **2. The proposed learning paradigm**

Specialist training

Learn computations

NoT

Convert architecture

Theta

Adapt weight geometry

Library of learned reasoning mechanisms

Binding

Abstraction

Comparison

Search

Verification

Recursion

**Train a generalist reasoning model**

Learn to invoke, coordinate and compose existing mechanisms

**Solve increasingly difficult problems**

Discover higher-order reasoning mechanisms

Consolidate successful computations back into the library

This is effectively an attempt to realize the abstraction-learning loop of DreamCoder in neural networks, using architectural conversion and learned weight-space geometry as enabling technologies.

Importantly, NoT and Theta are candidate instruments, not prerequisites. Neither currently establishes that learned reasoning mechanisms can be transplanted faithfully.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arXiv+2



## **3. Workstream A — Establish a controlled reasoning environment**

Before designing a new architecture, we need an environment in which we can distinguish learning a computation from learning to reason with it.

I would construct three progressively harder environments.

| Environment             | What it tests                          | Reference                                                                        |
| ----------------------- | -------------------------------------- | -------------------------------------------------------------------------------- |
| Algorithmic reasoning   | Executing known computations           | [CLRS](https://github.com/google-deepmind/clrs?utm_source=chatgpt.com)           |
| Compositional reasoning | Combining computations in unseen ways  | [MLC](https://www.nature.com/articles/s41586-023-06668-3?utm_source=chatgpt.com) |
| Inductive reasoning     | Discovering computations from examples | [ARC / mdlARC](https://github.com/mvakde/mdlARC?utm_source=chatgpt.com)          |

### **A1. Primitive library**

Initially, train small specialists on computations that are useful across different reasoning problems.

| Computation                 | Candidate architecture  |
| --------------------------- | ----------------------- |
| Variable binding            | Attention               |
| Relational inference        | GNN                     |
| Constraint propagation      | GNN / recurrent network |
| Spatial transformation      | CNN                     |
| Object correspondence       | Cross-attention         |
| Counting and state tracking | RNN / SSM               |
| Recursive composition       | Looped transformer      |
| Hypothesis verification     | Transformer             |

We should benchmark architectures against each other, rather than assume these assignments are optimal.

### **A2. Reasoning task generator**

Build a typed computational grammar that generates tasks with known underlying solutions.

For example:

Example generated reasoning problem

**Select the largest connected object, rotate it, and remove everything else.**

The individual operations are known, but their composition may be completely novel.

Create separate evaluation splits for unseen combinations, greater composition depth, larger inputs, unfamiliar representations and genuinely new operations.

For inductive reasoning, the model receives only demonstrations—not the program that generated them.

This becomes our primary experimental laboratory. ARC itself should initially be an external validation benchmark, not our development set.

## **4. Workstream B — Computational transplantation**

**Question:** Can we transplant reasoning capabilities into an existing neural network without relearning them?

This is the first major empirical contribution.

Train a specialist and integrate it into a small generalist transformer using several methods.

| Experiment | Integration method                     |
| ---------- | -------------------------------------- |
| B0         | Randomly initialized component         |
| B1         | Direct insertion of pretrained weights |
| B2         | Learned input/output adapters          |
| B3         | Standard knowledge distillation        |
| B4         | NoT progressive replacement            |
| B5         | NoT with causal alignment              |
| B6         | Theta-assisted integration             |

Include an untrained-guide NoT control to distinguish mechanism transfer from architectural inductive bias.

### **Architecture**

Rather than restricting experts to ordinary MoE feed-forward layers, give them access to a sequence of hidden states.

\\[ H\_{t+1}=F\_\theta(H_t)+ \sum_i g_i(H_t)B_iM_i(A_iH_t) \\]

Where:

- \\(M_i\\): independently trained reasoning mechanism.
- \\(A_i,B_i\\): learned representational interfaces.
- \\(g_i\\): routing function.
- \\(F\_\theta\\): shared generalist computation.

This lets an expert implement attention, recurrence or relational computation rather than merely a token-wise transformation.

Start with frozen specialists. If necessary, progressively relax that constraint.

**Success criterion:** Transplanted components retain their capabilities under distribution shift and reduce the compute required for the host model to acquire those capabilities.

## **5. Workstream C — Mechanistic interpretability**

Interpretability should function as an experimental instrument, not a separate research objective.

We need to determine whether transplantation genuinely transfers computation or simply provides a useful initialization.

| Experiment                            | What it establishes                                                           |
| ------------------------------------- | ----------------------------------------------------------------------------- |
| Activation patching                   | Whether information is transferred through the expected representations       |
| Expert ablation                       | Whether the transplanted mechanism is causally necessary                      |
| Counterfactual interventions          | Whether the mechanism responds correctly to changes in intermediate variables |
| Cross-model interchange interventions | Whether source and target implement corresponding causal computations         |
| Circuit tracing during NoT            | Whether computation is preserved, migrated or reconstructed                   |

For example, if a specialist computes object correspondence, intervene on the representation of the matched object.

Does the host model subsequently reason about the counterfactual object?

A successful transfer should preserve more than accuracy. It should preserve the relevant causal relationships.

This workstream could independently produce a paper on mechanistic conservation under architectural transformation.

## **6. Workstream D — Compositional reasoning pretraining**

**Question:** Does pretraining with reusable computations yield better reasoning than conventional end-to-end training?

Train the following models under matched compute budgets.

| Model                                | Pretrained primitives     | Learned composition |
| ------------------------------------ | ------------------------- | ------------------- |
| Dense transformer                    | No                        | Implicit            |
| Looped transformer                   | No                        | Implicit            |
| Conventional MoE                     | No                        | Yes                 |
| Modular transformer                  | Yes                       | Yes                 |
| Modular transformer + NoT            | Yes, heterogeneous        | Yes                 |
| Modular transformer + learned linker | Yes, heterogeneous        | Yes                 |
| Symbolic program synthesizer         | Exact symbolic primitives | Yes                 |

The symbolic baseline is particularly important. If all we accomplish is reproducing a symbolic interpreter less reliably, we have not made much progress.

Separate two experiments:

**D1. Execution:** Give the model the correct composition and test whether it can execute it reliably.

**D2. Induction:** Give the model only examples and require it to discover the appropriate composition.

The difference between D1 and D2 measures how much difficulty lies in computation versus reasoning about computation.

The primary evaluation should be held-out compositional generalization at matched training and inference compute.

## **7. Workstream E — Learn the geometry of reasoning**

This is where Theta becomes central.

Instead of training a weight-space model on arbitrary neural networks, construct a specialized corpus of reasoning networks.

Each training record would contain:

| Data                     | Purpose                                  |
| ------------------------ | ---------------------------------------- |
| Model checkpoints        | Learn parameter structure                |
| Training trajectories    | Learn capability acquisition             |
| Task specifications      | Identify intended computation            |
| Activation traces        | Learn representational structure         |
| Counterfactual responses | Identify causal mechanisms               |
| Successful compositions  | Learn relationships between computations |

### **E1. Representation geometry**

Determine whether networks implementing the same computation cluster together despite differences in architecture, initialization and parameterization.

Compare pretrained Theta embeddings against raw weights, activation embeddings, functional fingerprints and symmetry-aware weight representations.

### **E2. Learned integration**

Train a weight-space controller to generate the changes needed to integrate a specialist into a host:

\\[ \Delta W=D\_\phi(W\_{\mathrm{host}},z\_{\mathrm{skill}}) \\]

The controller learns across many host-specialist combinations.

At evaluation time, hold out both host models and skill families to test genuine transfer.

### **E3. Mechanism arithmetic**

Investigate whether combinations of skill representations correspond to useful combinations of computations.

For example:

\\[ z\_{\mathrm{compare}}+z\_{\mathrm{count}} \quad\longrightarrow\quad \text{compare quantities} \\]

Do not assume that the geometry is linear. Compare linear arithmetic against learned nonlinear composition operators.

The desired outcome is something akin to **LoRA for computational mechanisms**, where the geometry of useful adaptations is itself pretrained.

## **8. Workstream F — Cumulative learning**

This is the centerpiece of the long-term program.

Once a model learns a successful composition, extract or distill that computation into a reusable component.

Illustrative hierarchy: newly acquired computations become primitives for subsequent learning.

Compare four learning systems:

- Static primitive library.
- Growing library of manually specified primitives.
- Automatically discovered reusable abstractions.
- Conventional continual pretraining.

The critical metric is the marginal compute cost of acquiring the next capability as the library grows.

Desired experimental outcome, not observed results. Task difficulty must be controlled to distinguish cumulative learning from easier later tasks.

If the growing library produces increasingly favorable learning curves, we have evidence for cumulative intelligence at the training level.

This is closely related to [DreamCoder](https://arxiv.org/abs/2006.08381?utm_source=chatgpt.com) and [HOUDINI](https://arxiv.org/abs/1804.00218?utm_source=chatgpt.com). Our proposed distinction is learning to integrate and consolidate computations within neural representations, rather than relying exclusively on symbolic composition.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arXiv+1



## **9. Workstream G — Foundation-model scaling**

Only pursue this once the preceding results justify it.

| Stage | Model size | Objective                             |
| ----- | ---------- | ------------------------------------- |
| G1    | 1–5M       | Controlled algorithmic reasoning      |
| G2    | 10–30M     | Compositional and inductive reasoning |
| G3    | 50–100M    | ARC-style generalization              |
| G4    | 100M–1B    | Language-mediated reasoning           |
| G5    | 1B+        | Modular foundation-model pretraining  |

Vakde's more recent work reports a 100M-parameter looped transformer achieving 37% on the ARC-AGI-2 Kaggle benchmark, making that architecture a particularly relevant eventual baseline.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://mvakde.github.io\&sz=32)

Mithil Vakde's Homepage



At the foundation-model stage, investigate whether reusable mechanisms improve reasoning across mathematics, coding, planning and scientific problem-solving.

The economic comparison must include specialist training, integration, controller training and composition training—not merely the final pretraining run.

## **10. Initial experimental sprint**

I would deliberately avoid starting with the full system.

| Sprint | Deliverable                                         | Priority    |
| ------ | --------------------------------------------------- | ----------- |
| 0      | Procedural reasoning task generator and OOD splits  | Essential   |
| 1      | Dense, looped and MoE transformer baselines         | Essential   |
| 2      | Eight independently trained reasoning specialists   | Essential   |
| 3      | Frozen specialist insertion with learned interfaces | Essential   |
| 4      | NoT conversion experiments                          | High        |
| 5      | Compositional and inductive generalization tests    | Essential   |
| 6      | Causal verification of transferred mechanisms       | High        |
| 7      | Theta embedding and adaptation experiments          | Conditional |
| 8      | Growing library and consolidation experiments       | Conditional |

**Initial proposed budget:** 10–30 GPU-hours for pilot experiments, with a 100 GPU-hour ceiling before reviewing the results. These are planning allocations, not benchmarked runtime estimates.

Provisional advancement criteria:

- At least 95% primitive accuracy on controlled held-out problems.
- Meaningful capability preservation after transplantation.
- At least a 10 percentage-point improvement on a held-out composition split, or a 2× reduction in compute to matched accuracy.
- Replication across multiple random seeds and task families.
- Demonstrable causal dependence on transplanted mechanisms.

These thresholds are deliberately chosen research gates, not established standards.

## **11. Publication strategy**

| Paper                                       | Central contribution                                                                         |
| ------------------------------------------- | -------------------------------------------------------------------------------------------- |
| **I. Computational Transplantation**        | Transfer reasoning mechanisms between architectures without rediscovering them.              |
| **II. Compositional Pretraining**           | Improve reasoning generalization and learning efficiency using pretrained neural primitives. |
| **III. Weight-Space Geometry of Reasoning** | Learn how reasoning mechanisms can be represented, adapted and integrated.                   |
| **IV. Cumulative Neural Learning**          | Demonstrate that acquired computations reduce the cost of acquiring future computations.     |
| **V. Compositional Foundation Models**      | Establish whether the paradigm scales to general-purpose intelligence.                       |

These are candidate contributions, not confirmed publication gaps. In particular, HOUDINI, Neural Interpreters, differentiable neural libraries and generalist neural algorithmic learners warrant a deeper novelty audit before committing to the architecture.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://proceedings.neurips.cc\&sz=32)

NeurIPS Proceedings+3



## **The guiding research question**

I would ultimately organize the entire program around one question:

**Can we make the acquisition of reasoning capabilities a cumulative process in neural weight space?**

NoT potentially provides portability. Theta potentially provides adaptation geometry. ARC provides a test of generalization. Mechanistic interpretability provides verification.

But the real contribution would be a new training paradigm in which learning one computation makes learning the next computation systematically cheaper.

## Local pilot

### Architecture–computation atlas

The first experiment measures associative recall. Each sequence contains distinct key–value pairs followed by a query key. An exact lookup gives the target value. The Set MLP, GRU, and transformer train on 4-, 6-, and 8-token sequences. They share held-out evaluation batches at those lengths and at 12 and 16 tokens. Training excludes evaluation examples even when their key–value pairs appear in a different order.

```sh
uv venv --python 3.13
uv pip install -r requirements.txt
.venv/bin/python -m atlas
```

The default [configuration](configs/binding.yaml) runs three seeds per architecture on one CPU thread. It saves accuracy and loss by length, examples and tokens seen, parameter counts, and training time in `runs/binding/atlas.sqlite3` and `runs/binding/metrics.parquet`. Each scheduled checkpoint saves model weights in Safetensors and AdamW state in a separate file. Re-running the command resumes from the last recorded checkpoint. Pass `--until-step 100` to pause after the first checkpoint for every trial. Optional `--device mps` and `--device cuda` paths depend on local hardware and PyTorch support. The CPU path has been exercised.

The first CPU run used 76,800 training examples per seed. Final accuracies are means across the three seeds. The reported sample counts are from the first scheduled checkpoint where every seed cleared 95% accuracy at both longer lengths.

| Model | Parameters | 4–8 tokens | 12 tokens | 16 tokens | Examples to 95% |
| --- | ---: | ---: | ---: | ---: | ---: |
| Set MLP | 3,184 | 100% | 100% | 100% | 38,400 |
| GRU | 6,960 | 23.54% | 9.21% | 5.70% | Threshold unmet |
| Transformer | 10,160 | 100% | 100% | 100% | 25,600 |

The Set MLP receives the query alongside each pair as an architectural prior. This pilot used a shared optimizer configuration and training-example budget. The models differ in parameter count, and the run did not include architecture-specific tuning or a matched-FLOP comparison.

### Stage 1 binding mechanism probes

```sh
.venv/bin/python -m atlas.probe
```

The probe reads the Set MLP and transformer checkpoints at steps 100 and 600. It uses 1,024 fresh cases per sequence length (8 and 16) with a separate seed. For the value controls, the same previously unused value replaces either the queried value or a distractor value. For the transformer routing intervention, the probe brings in the relative attention weights over pairs from a different query on the same input. It keeps the original value vectors, query residual, and attention weight on the query token.

| Intervention at step 600 | Expected prediction | Mean accuracy at 16 tokens |
| --- | --- | ---: |
| Set MLP, zero the matched pair’s activation | Original value | 0.29% |
| Set MLP, zero a distractor pair’s activation | Original value | 100% |
| Set MLP, patch the matched pair’s activation from the value edit | Replacement value | 100% |
| Set MLP, patch the distractor’s activation from the value edit | Original value | 100% |
| Set MLP, patch the two affected pair activations from a query edit | Value for the new query | 95.87% |
| Transformer, zero both query-position attention head outputs | Original value | 7.00% |
| Transformer, patch routing in both heads from a query edit | Value for the new query | 99.32% |
| Transformer, patch the matched pair’s value vectors | Replacement value | 99.97% |
| Transformer, patch a distractor pair’s value vectors | Original value | 100% |

Both models had 100% clean accuracy at step 600 across three seeds. The matched pair’s activation was necessary for the Set MLP under zero ablation. In the transformer, changing pair routing was sufficient to switch the retrieved value while keeping the value vectors fixed. Patching only the matched value vectors also switched the output with routing held fixed. At step 100, patching transformer routing reached 14.71% on the same cases. These are within-model interventions on associative recall.

The per-seed results, baseline-correct subsets, logit margins, attention statistics, and checkpoint hashes are in `runs/binding/mechanisms.parquet`.

### Procedural grid benchmark

Grid programs select a four-connected, same-color object, apply a sequence of transformations, and render that object alone. `Program.trace` exposes intermediate object states. The generator uses Python’s standard library and supports matching execution and induction tasks.

```sh
mkdir -p runs/grid
python3 -m reasoning_tasks --split composition --mode execution --count 100 --seed 0 > runs/grid/composition-execution.jsonl
python3 -m reasoning_tasks --split composition --mode induction --count 100 --seed 0 > runs/grid/composition-induction.jsonl
```

Execution inputs contain the generating program. Induction inputs contain demonstrations and a query grid. Each record stores the expected query output in `target`, outside the model’s `input`. Matching generation options produce the same task IDs, query grids, and targets across modes.

| Split | Evaluation condition |
| --- | --- |
| `train`, `iid` | Same grammar and grid sizes with separate random streams |
| `composition` | A selector–transform pairing excluded from training |
| `depth` | Three or four transforms instead of one or two |
| `size` | 13–15 cells per side instead of 8–10 |
| `representation` | Sparse shape and cell coordinates |
| `operation` | Topmost-object selection, an operator held out from training |

Run `.venv/bin/python -m pytest -q` to check exact labels, split rules, and checkpoint replay.
