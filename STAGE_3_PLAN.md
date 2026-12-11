This is a meaningful result. It shifts the research priority away from architectural conversion and toward **reusing independently learned computations during reasoning pretraining.**

The implantation result is the strongest evidence we've obtained so far.

| Hypothesis                                                | Evidence so far                 |
| --------------------------------------------------------- | ------------------------------- |
| Reasoning mechanisms can be causally identified           | Supported                       |
| Mechanisms can be aligned across architectures            | Partially supported; asymmetric |
| Architectural conversion saves compute                    | Negative in this setting        |
| Frozen computational specialists accelerate learning      | Supported for binding           |
| Specialists outperform conventional primitive pretraining | Not yet established             |
| Reusable mechanisms improve general reasoning             | Untested                        |

The distinction between the last three is particularly important.

## **1. Interpreting the compute savings**

Estimated compute to reach 95% held-out accuracy, relative to scratch

Scratch training

**100%**

Implantation, including specialist training

**22.8%**

Implantation alone

**7.4%**

Marginal compute reduction

# **13.5×**

Total compute reduction

# **4.4×**

The total compute reduction is more important scientifically. It suggests that the benefit is not entirely explained by shifting computation into an earlier training stage.

However, we need the compute-to-threshold result for the conventionally pretrained host. Both models reaching 100% tells us little about their relative learning efficiency. If ordinary pretraining is equally efficient, we have demonstrated transfer learning rather than a new advantage of modularity.

## **2. Stage 3 — From computation to reasoning**

I would now stop expanding the binding experiments and move toward heterogeneous reasoning mechanisms.

Train four additional specialists:

| Mechanism              | Task                               | Reasoning contribution    |
| ---------------------- | ---------------------------------- | ------------------------- |
| Correspondence         | Match permuted entities            | Analogy                   |
| Comparison             | Identify relational differences    | Discrimination            |
| Constraint propagation | Eliminate inconsistent assignments | Deduction                 |
| Transformation         | Execute spatial or symbolic rules  | Abstraction and induction |

Binding plus these four gives us a reasonable initial library.

The crucial change is that the next tasks should require **discovering which computation to perform**, not merely executing a predetermined computation.

**Demonstrations of an unfamiliar task**

No operation labels or execution trace supplied

**Small reasoning controller**

Infer an appropriate computational strategy

Binding

Correspondence

Comparison

Constraints

Transformation

Shared core

**Solution to an unseen problem**

This is where the existing procedural grid generator becomes particularly valuable.

## **3. The experimental matrix**

| Model                                      | What it controls for                |
| ------------------------------------------ | ----------------------------------- |
| Dense transformer from scratch             | Conventional training               |
| Dense transformer pretrained on primitives | Conventional curriculum learning    |
| Randomly initialized modular model         | Architectural advantage             |
| Jointly trained modular model              | Ordinary modular learning           |
| Frozen pretrained specialists              | Computational reuse                 |
| Adaptable pretrained specialists           | Computational reuse with plasticity |
| Oracle-routed specialists                  | Upper bound on routing performance  |
| Symbolic interpreter                       | Exact computation baseline          |

Match accessible input information, training data, active inference compute and total training compute wherever possible. Report trade-offs where they cannot all be matched simultaneously.

Evaluate separately on:

- Unseen combinations of known operations.
- Compositions deeper than those seen during training.
- Induction of latent rules from demonstrations.
- New operations that can be constructed from existing operations.
- New operations that genuinely require acquiring additional capabilities.

The last two distinguish compositional generalization from continual learning.

## **4. Test the economics of reuse**

The strongest version of our hypothesis is not that pretrained specialists accelerate one task. It is that **their economic value compounds across subsequent tasks.**

**Illustrative specialist amortization**

Number of downstream tasks sharing one specialist: 5

Average relative compute per task

# **10.5%**

Compute reduction

# **9.5×**

Hypothetical extrapolation using the observed binding costs. Assumes identical downstream task costs and no additional integration overhead. This is not an experimentally established scaling law.

We should actually measure this curve across diverse downstream reasoning tasks and compare it against a continually pretrained dense model.

## **5. Revised research priorities**

| Workstream                            | Decision                                     |
| ------------------------------------- | -------------------------------------------- |
| Architecture–computation atlas        | Continue selectively                         |
| Mechanistic interpretability          | Use to verify transferred computations       |
| Network of Theseus                    | Deprioritize until conversion is necessary   |
| Specialist implantation               | Expand aggressively                          |
| Compositional and inductive reasoning | Immediate priority                           |
| Cumulative abstraction learning       | Next major milestone                         |
| Theta-like learned linker             | Defer until integration becomes a bottleneck |
| Cloud GPU training                    | Still unnecessary                            |

I would also preserve the negative NoT results. They suggest that architectural portability and computational efficiency are different properties, which is scientifically useful.

## **6. Stage 3 advancement criteria**

My proposed gates would be:

- Replicate implantation benefits across at least three distinct reasoning primitives.
- Beat conventional primitive pretraining in compute-to-threshold.
- Demonstrate improved generalization to unseen heterogeneous compositions.
- Establish that the controller can discover useful compositions without oracle routing.
- Verify through ablation and counterfactual intervention that the pretrained modules are actually performing the relevant computations.

I'm basing this assessment on your reported results rather than an independent audit of the local report or FLOP accounting.

**The research is now at an interesting inflection point.** We have preliminary evidence that learned computation can be reused economically. The next question is whether intelligence itself can benefit from that reuse—or whether we have simply found an efficient way to teach a network associative recall.