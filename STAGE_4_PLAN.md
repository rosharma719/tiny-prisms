I think your clarification changes what we should optimize for. **We should be studying how prior learning enables the discovery of new ideas, not merely how to execute known computations more efficiently.**

Stage 3 is an encouraging result, but its most scientifically interesting finding may actually be its failure on the genuinely new operation.

## **1. Where we stand**

Pretraining compute reduction

# **4.01×**

Relative to the field-matched transformer

Stage 2 compute reduction

# **3.37×**

Relative to conventional primitive pretraining

**Generalization from demonstrations**

Specialist library

Shared transformer

**Unseen two-operation rules**

99.22%

95.31%

**Three-operation rules**

97.92%

84.64%

The generalization advantage increases with composition depth in the reported experiments.

We now have evidence for efficient computational reuse, causal utilization of specialists, and systematic generalization within a known family of operations.

We don't yet have evidence for **concept formation**.

## **2. A hierarchy of reasoning**

I would distinguish five levels of intelligence in our experimental environment.

| Level | Capability                                            | Status                                            |
| ----- | ----------------------------------------------------- | ------------------------------------------------- |
| 1     | Execute a learned operation                           | Demonstrated                                      |
| 2     | Compose known operations                              | Demonstrated                                      |
| 3     | Infer an unseen composition from examples             | Demonstrated within a restricted hypothesis space |
| 4     | Discover a previously unrepresented abstraction       | Untested                                          |
| 5     | Use that abstraction to discover further abstractions | Untested                                          |

Levels 4 and 5 are where I think your interests lie.

Consider a mathematician learning linear algebra. The value isn't simply acquiring a collection of matrix operations. It's acquiring a conceptual framework that subsequently makes previously unrelated problems easier to understand.

Can neural network training exhibit that property?

## **3. Reconsidering what Theta could be useful for**

Previously, we considered using weight-space geometry to integrate pretrained specialists.

Perhaps the more interesting application is **learning how to form new concepts from existing ones.**

Suppose we train networks on different relational concepts:

- Equality and equivalence.
- Ordering and comparison.
- Symmetry and invariance.
- Composition and inverses.
- Correspondence and analogy.

Can a weight-space controller learn transformations that help a model acquire entirely new relational concepts from very few examples?

Rather than learning a geometry of expert integration, we would be learning a **geometry of conceptual acquisition**.

This returns us to your original idea of a new kind of training, rather than another MoE architecture.

## **4. Stage 4 — Concept formation**

I would change the roadmap substantially.

| Experiment                  | Research question                                                                                       |
| --------------------------- | ------------------------------------------------------------------------------------------------------- |
| 4A. Concept invention       | Can the model infer a rule outside its existing library?                                                |
| 4B. Abstraction transfer    | Does acquiring that rule improve learning on structurally related but superficially different problems? |
| 4C. Concept consolidation   | Can the model retain the new abstraction without extensive retraining?                                  |
| 4D. Learning to learn       | Does repeated concept acquisition improve subsequent learning efficiency?                               |
| 4E. Weight-space adaptation | Can we learn reusable parameter transformations that accelerate conceptual acquisition?                 |

### **A concrete laptop-trainable experiment**

Teach a model equality, correspondence and permutations, but never explicitly teach it equivalence classes.

Then present tasks whose solutions require partitioning entities according to an inferred equivalence relation.

Give the model a small number of demonstrations and allow limited adaptation.

Afterwards, test whether learning this abstraction improves its ability to solve problems involving interchangeable objects, invariant structure and relational analogy—in entirely different representations.

The distinction is that we're testing whether the model acquires an organizing concept, not simply whether it learns another grid transformation.

We would need to ensure the demonstrations actually identify the intended relation and that the existing operations can express it, even if no explicit implementation has been taught.

## **5. What would convince me?**

Compare the existing specialist library, a conventional pretrained transformer, a meta-trained transformer, a symbolic abstraction-learning system, and a model with learned weight-space adaptation.

Measure:

- Examples required to acquire a new concept.
- Total compute required for acquisition.
- Transfer to unfamiliar problem families.
- Retention of previously acquired concepts.
- Whether prior concept acquisition accelerates subsequent acquisition.

Crucially, evaluate on **held-out concept families**, not merely held-out combinations of familiar operations.

I would also audit the current feature views to establish how much reasoning structure we are supplying to the model. I haven't independently inspected the local Stage 3 report, so the conclusions above remain conditional on those controls.

## **6. The revised research direction**

| Original direction                | Revised direction                  |
| --------------------------------- | ---------------------------------- |
| Reusable computational primitives | Reusable conceptual abstractions   |
| Learning expert routing           | Learning to discover structure     |
| Architectural conversion          | Transfer of learned understanding  |
| Weight-space integration          | Geometry of conceptual learning    |
| Efficient execution               | Efficient acquisition of new ideas |
| Compositional pretraining         | Cumulative reasoning pretraining   |

I would keep our existing specialists as experimental infrastructure, but stop treating their expansion as the primary research objective.

**The question I now want to answer is whether we can train neural networks so that understanding one idea makes understanding another idea easier.**

That is a considerably more ambitious hypothesis than efficient modular computation, and we can still begin testing it entirely on CPU.