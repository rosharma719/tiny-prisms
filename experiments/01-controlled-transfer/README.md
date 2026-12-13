# 01 · Controlled transfer

These CPU experiments test binding, composition, and algebra in small models with exact verifiers. The stages progress from identifying a computation to trying to reuse it through frozen modules, direct weight transport, and growth across widths.

| Stage | Method | Result |
| --- | --- | --- |
| [1 · Binding and grid fixtures](stage-01.md) | Train three architectures on key–value recall and intervene on the learned retrieval paths | The Set MLP and transformer generalized to longer sequences. Matched-pair and attention interventions switched their answers. |
| [2 · Computational transplantation](stage-02.md) | Align and convert independently trained specialists, then implant a frozen binding module for lookup and substitution | Implantation used 22.8% of the estimated scratch compute to the threshold, including specialist training. Progressive conversion cost more than direct training. |
| [3 · Demonstration-only composition](stage-03.md) | Route among five pretrained operations from demonstrations and compare symbolic and shared-model controls | The library scored 99.22% on held-out two-operation compositions and 97.92% on three-operation rules. The novel primitive remained unlearned. |
| [4 · Concept formation](stage-04.md) | Infer a graph partition from labeled examples and compare a symbolic fixed-point solver and supervised capacity control | The best neural arm reached 68.67% balanced pair accuracy and zero exact partitions on larger graphs. |
| [5 · Mathematical transfer](stage-05.md) | Move an algebra specialist into a transformer using implantation, distillation, conversion, or weight-space updates | Frozen implantation transferred the capability in all runs. Extended distillation internalized it in two of three identity-coded F7 hosts. |
| [6 · Shared ancestry](stage-06.md) | Transport algebra between hosts initialized from a common scaffold, with separate training and prefix replacement | Prefix replacement recovered two transfers after divergence. One saved compute against matched fine-tuning. |
| [7 · Transport after divergence](stage-07.md) | Compare five transport methods, prefix replacement, and matched fine-tuning after stronger divergence | Fine-tuning passed in 9/9 trials and prefix replacement in 2/9. The new methods added zero passes. |
| [8 · Multi-scale training](stage-08.md) | Compare consolidation and cross-scale consistency with fixed narrow training and full fine-tuning | Fixed narrow training had the lowest median compute to the F7 gate. Every arm failed the exploratory F11 gate. |
| [9 · Capacity qualification](stage-09.md) | Compare proof reasoners of different widths with raw equations and with the same frozen witness frontend | The wide raw-equation model failed. With supplied witnesses, widths 16 and 48 both passed in all three seeds. [As-run methodology](stage-09-methodology.md) |

The [learning dynamics phase](../02-learning-dynamics/) revisits Stage 9 with longer training and tuned narrow baselines.
