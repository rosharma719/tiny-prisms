Stage 6 is the closest we've come to demonstrating your original idea. **A smaller model acquired mathematical reasoning, and that capability was transferred directly into a larger model's weights without retaining a separately executing specialist.**

However, the results also identify what may be the fundamental bottleneck: maintaining compatibility between independently evolving neural networks.

## **1. What we have actually established**

| Research hypothesis                                          | Status                           |
| ------------------------------------------------------------ | -------------------------------- |
| Smaller models can acquire useful reasoning capabilities     | Demonstrated                     |
| Larger models can internalize those capabilities             | Demonstrated                     |
| Direct weight transfer can accomplish this                   | Demonstrated in limited settings |
| Direct transfer is cheaper than fine-tuning                  | Inconsistent                     |
| NoT improves transfer economics                              | Negative so far                  |
| Theta-like integration outperforms simple weight operations  | Negative so far                  |
| Multiple reasoning capabilities can accumulate independently | Negative so far                  |

The successful compute comparison is promising:

Matched successful trial, including donor specialization

Conventional fine-tuning

**5.72 GFLOPs**

Small-to-large weight transfer

**3.10 GFLOPs**

# **45.8% less compute**

One successful paired trial. The other successful trial favored fine-tuning, so a systematic efficiency advantage remains unproven.

## **2. The underlying problem: representational drift**

The host-divergence result is arguably more interesting than the compute result.

Conceptual weight-space illustration. Independently trained networks may develop incompatible internal representations.

A capability encoded in a weight update is not necessarily independent of the network in which it was learned.

Formally, if the donor learns a useful update \\(\Delta W\\), there is no guarantee that

\\[ f\_{W+\Delta W} \quad\text{and}\quad f\_{W+\delta+\Delta W} \\]

implement the same reasoning capability after the host has independently acquired an update \\(\delta\\).

Our sequential acquisition failures suggest that this dependency matters substantially.

**This is precisely where I would concentrate the Theta research.**

Rather than learning a universal representation of neural weights, learn how to transport a capability update between different points in weight space.

## **3. Stage 7 — Capability transport**

Suppose a donor acquires algebra at one point in weight space. We want to reproduce that acquisition at another point without independently relearning algebra.

\\[ T\_\phi(W_S,W_H,\Delta W_S) \longrightarrow \Delta W_H \\]

This resembles parallel transport in differential geometry, although we have not established that neural capability updates possess the requisite geometric structure.

I would investigate five approaches, ordered by complexity.

| Experiment | Method                                                     |
| ---------- | ---------------------------------------------------------- |
| 7A         | Weight permutation and symmetry alignment                  |
| 7B         | Activation-based coordinate alignment                      |
| 7C         | Fisher-weighted updates that protect existing capabilities |
| 7D         | Jacobian-based transport of functional changes             |
| 7E         | Theta-like learned nonlinear transport                     |

The fourth is particularly interesting.

Instead of matching the donor's weights, match the **change in computation caused by acquiring the capability**.

Let

\\[ \Delta f_S(x)= f\_{W_S+\Delta W_S}(x)-f\_{W_S}(x). \\]

Seek a host update that produces the corresponding functional change while preserving unrelated behavior:

\\[ \min\_{\Delta W_H} \mathcal L\_{\text{transfer}} +\lambda\mathcal L\_{\text{retention}} +\gamma\\|\Delta W_H\\|^2. \\]

We can investigate local Jacobian approximations and low-rank solutions entirely on CPU. The eventual question is whether a learned controller can amortize this optimization across many transfers.

## **4. Make compatibility a training objective**

There is another possibility that I increasingly favor: **train foundation models to be receptive to future reasoning capabilities.**

Instead of solving compatibility after two networks have diverged, explicitly optimize for transferability during pretraining.

| Conventional pretraining                 | Transfer-compatible pretraining               |
| ---------------------------------------- | --------------------------------------------- |
| Optimize current task performance        | Optimize performance and future adaptability  |
| Internal representations evolve freely   | Preserve selected representational interfaces |
| Parameter updates need only work locally | Encourage portable capability updates         |
| Future learning is expensive             | Future learning is explicitly optimized       |

A meta-training objective could simulate the complete process:

1. Branch a small donor from a shared model.
2. Teach it a mathematical capability.
3. Independently train the larger host.
4. Transfer the donor's learned update.
5. Reward successful acquisition, retention and low integration cost.

The system would learn not just mathematical reasoning, but a parameterization conducive to acquiring reasoning from other networks.

This is closer to your original conception of a fundamentally different training paradigm.

## **5. Where NoT and Theta now fit**

| Technology                   | Revised purpose                                                       |
| ---------------------------- | --------------------------------------------------------------------- |
| NoT                          | Translate capabilities when architectural compatibility is absent     |
| Theta                        | Learn transformations that compensate for representational divergence |
| Meta-learning                | Make future capability acquisition easier                             |
| Mechanistic interpretability | Verify that transferred reasoning is actually preserved               |
| Mathematics                  | Measure substantive reasoning transfer and generalization             |

Neither NoT nor Theta has earned its computational cost in our experiments yet. But we now have a concrete problem for them to solve, rather than including them simply because they are promising technologies.

## **6. Stage 7 success criteria**

I would keep this stage entirely laptop-trainable and require:

- Reliable transfer after 360 independent host updates.
- Lower median total compute than fine-tuning across paired seeds, counting failed transfers.
- Sequential acquisition of algebra, logic and quadratic reasoning without substantial forgetting.
- Transfer to held-out mathematical task families.
- Evidence that learned transport outperforms simple alignment and prefix replacement.

I'm assessing your reported results, not independently auditing the local Stage 6 report.

## **7. The longer-term vision**

I increasingly think our research question should be:

**Can we pretrain a foundation model so that independently acquired intelligence becomes easy to incorporate?**

That is different from making models easier to fine-tune, building ensembles, or simply improving distillation.

Imagine maintaining a large foundation model alongside a population of cheap experimental reasoning models. Those smaller models explore different curricula, architectures and mathematical problems. When one discovers a useful reasoning strategy, its learned capability can be consolidated into the foundation model.

The expensive model would no longer need to personally undergo every learning experience from which it benefits.

Stage 6 provides a limited proof of possibility. Stage 7 should establish whether we can turn that possibility into a reliable learning mechanism.