These are encouraging results. We now have two independently trained implementations of associative recall that generalize perfectly to longer sequences, and causal evidence identifying how each performs retrieval.

**The next experiment should test whether learned computation is portable, rather than simply whether it is interpretable.**

## **1. What we've established**

| Hypothesis                                                     | Status                |
| -------------------------------------------------------------- | --------------------- |
| Different architectures can learn the same reasoning operation | Supported             |
| Small networks can generalize beyond training lengths          | Supported             |
| Learned computations can be causally localized                 | Supported for binding |
| Mechanisms are equivalent across architectures                 | Untested              |
| Mechanisms can be transplanted                                 | Untested              |
| Transplantation reduces learning costs                         | Untested              |
| Transplanted mechanisms support novel reasoning                | Untested              |

The Set MLP and transformer results are particularly useful because we have two functioning implementations with different computational structures.

The GRU result is interesting but not yet an architectural conclusion, given the differences in parameter counts and input representation.

## **2. Stage 2 — Computational transplantation**

I would pursue three experiments in order.

### **2A. Cross-architecture causal alignment**

Train lightweight maps between the intermediate representations of the Set MLP and transformer.

Then perform counterfactual interventions across models, rather than within them.

**Transformer**

Attention-based retrieval

**Set MLP**

Pairwise retrieval

**Cross-model interventions**

Does transferring an intermediate computational state produce the expected counterfactual output?

Compare linear alignment, low-rank alignment and small nonlinear adapters against shuffled controls.

Evaluate on examples and interventions not used to train the alignment maps.

### **2B. Network of Theseus**

Convert the transformer into a Set MLP-based architecture, and attempt the reverse direction, using compatible input information.

| Condition                   | Purpose                          |
| --------------------------- | -------------------------------- |
| Target trained from scratch | Baseline                         |
| Output distillation         | Behavioral transfer              |
| Representation distillation | Internal representation transfer |
| Progressive NoT             | Architectural conversion         |
| NoT with causal alignment   | Explicit mechanism preservation  |
| NoT with untrained guide    | Inductive bias control           |

Measure training FLOPs, OOD accuracy and preservation of the causal relationships identified in Stage 1.

This gives us a direct test of whether NoT transfers reasoning computations or merely improves initialization.

### **2C. Implantation into a reasoning model**

This is the experiment most directly relevant to our ultimate objective.

Create a new transformer that must solve problems requiring multiple binding operations. Insert our pretrained binding mechanism through small trainable interfaces.

Compare:

- Transformer trained from scratch.
- Transformer with a randomly initialized expert.
- Transformer with a frozen pretrained expert.
- Transformer with an adaptable pretrained expert.
- Transformer with a NoT-converted expert.

Test on multi-hop retrieval, variable substitution and unseen binding compositions.

The pretrained expert must demonstrate an advantage beyond what can be explained by additional parameters, privileged inputs or training data.

## **3. Metrics that matter**

| Metric                                                | Provisional target    |
| ----------------------------------------------------- | --------------------- |
| Transplanted primitive accuracy                       | ≥95%                  |
| Cross-model counterfactual fidelity                   | ≥95%                  |
| Integration compute relative to learning from scratch | ≤50%                  |
| Held-out composition improvement                      | ≥10 percentage points |
| Cloud GPU consumption                                 | Zero                  |

These are proposed research gates, not established benchmarks. Report both marginal integration cost and total cost including specialist training.

## **4. What I would defer**

I would **not** expand to hundreds of specialists, train a Theta-like model, or run large ARC experiments yet.

First establish that a single learned computation can be extracted, transferred and productively reused in a new reasoning system.

If that works, expand to counting, relational inference and constraint propagation. If it fails, understanding why is more valuable than scaling the existing experiment.

The most exciting near-term result would be demonstrating that a tiny transformer can acquire a new reasoning capability more cheaply by incorporating another network's learned computation than by learning it itself.

That would be our first meaningful evidence for a new training paradigm.