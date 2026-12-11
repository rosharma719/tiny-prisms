# Final CPU diagnostic for a reasoning capacity gap

The benchmark **did not qualify for a transfer experiment**. The wide model failed on guarded proofs from raw equations. With the same frozen algebra specialist supplying local witnesses to both widths, the 16-channel and 48-channel graph reasoners each cleared the proof gate in all three seeds. These outcomes leave the proposed small-to-large reasoning interaction untested. This concludes the current experimental iteration.

## Why this was the next test

In Stage 8, the F7 medians at 1:8 were 183.60 GFLOPs for full fine-tuning, 93.99 for consolidation, 89.71 for consistency, and 80.46 for fixed narrow training. The passing consolidation checkpoints still passed when their extra width was zeroed. The F11 follow-up also fell short with full fine-tuning. Neither setting supplied a task that a large model could solve reliably and a tuned small model could not. [Stage 8 results](STAGE_8_RESULTS.md)

## Proof benchmark and qualification gate

**A** solves a normalized affine equation (a x+b=y) over F11. **B** decides which facts follow from a directed implication graph when given each rule's verified local premise. **C** receives the graph and raw equations. Its target is the complete set of witnesses (x) for which the goal follows. All edges along a proof path must hold for the same witness. Individual satisfiability or reachability through the union of all edges is insufficient.

Every test pair consists of a provable claim and an unprovable counterpart. An algebra intervention changes one equation while holding the graph fixed. A logic intervention changes one rule's availability while holding all equations fixed. The goal remains reachable in the union graph in both cases. Tests include four-step proofs and five-step proofs, with training on three- and four-step graphs. Vertex IDs and edge order are randomized. Targets come from exhaustive forward chaining, independently for each of the eleven witnesses.

The shared graph architecture uses the same six rounds of message propagation at each width. Width changes the number of learned state channels. Raw proof training supervises the reachable witness sets at intermediate nodes as well as at the goal. Models never receive solved edge witnesses in the raw-equation condition. The primary metric is **paired exact proof accuracy**. Both graphs in a pair must have the correct complete goal-witness set. The criterion was at least 90% in the worst of the four test cells, with a meaningful size gap of at least ten percentage points before running transfer comparisons. Each cell contains 128 matched pairs.

## What qualified

| Condition | Narrow graph, 16 channels | Wide graph, 48 channels |
| --- | ---: | ---: |
| Raw equations, seed-0 learning-rate screen | 0.00% | 3.12–3.91% |
| Raw equations, selected setting on two fresh wide seeds | — | 6.25% in both |
| Exact local witnesses supplied, three seeds | 91.41–95.31% | 96.88–99.22% |
| Frozen learned witnesses supplied, three seeds | 90.62–95.31% | 96.88–98.44% |

Values are the range of each seed's worst-cell paired exact accuracy. The raw-equation screen used widths 8, 16 and 48 and learning rates 0.003 and 0.008, with 1,100 updates per trial. Rates and checkpoints were selected by validation for the fresh wide seeds. The wide model's worst-cell binary verdict score was 56.25% in each fresh seed, and its paired accuracy was well below the gate. A wider raw graph reasoner therefore did not supply the prerequisite positive C baseline.

The separate B controls achieved 100% paired accuracy at widths 8 and 48 in all three seeds when given verified premises. The raw A heads did not master the affine grid under the tested training schedule. The existing 2,507-parameter Stage 5 specialist, however, solved the entire 1,210-equation affine grid for each of its three F11 checkpoints. It supplies soft witness predictions by composing its learned inverse subtraction and scaling steps. The learned-witness diagnostic freezes that frontend and supplies the same predictions to both proof widths. Thresholds for the proof readout are selected on separate validation pairs. [Stage 5 results](STAGE_5_RESULTS.md)

With that shared interface, the 16-channel proof path has 635 active graph parameters, alongside the same frozen arithmetic frontend used by the wider control. It passes in all three seeds, even on the longer test graphs. The 8-channel graph falls below the gate under both witness controls, but the 16-channel result rules out a large-model requirement under this interface. The contrast between raw and supplied witnesses localizes a bottleneck in learning to convert equations into usable proof states. It does not establish that a wide network is required to combine the capabilities, or that a small raw-equation model has already learned to do so.

## Decision

The two usable interpretations lead to the same decision. With raw equations, the larger model does not meet the prerequisite. With a shared numerical interface, the narrower graph reasoner already meets the proof gate. The conditional full-training, primitive-pretraining, distillation, growth, and consolidation comparison therefore did not run. The results support the existing findings on frozen reuse and some forms of internalization. They leave open whether cheaper small-model learning can accelerate a reasoning task that genuinely requires larger capacity. This closes the iteration at the qualification gate.

## Reproduce on CPU

The learned-witness control uses the Stage 5 F11 specialist checkpoints in `runs/stage5/`.

```sh
.venv/bin/python -m atlas.stage9.train --mode tune
.venv/bin/python -m atlas.stage9.train --mode primitives
.venv/bin/python -m atlas.stage9.train --mode confirm --widths 48 --seeds 1 2
.venv/bin/python -m atlas.stage9.diagnose
.venv/bin/python -m atlas.stage9.summarize
.venv/bin/python -m pytest -q
```

Model checkpoints and per-cell ledgers are under `runs/stage9/`. Training FLOP estimates cover the major matrix operations. The witness-control ledger excludes the previously trained arithmetic frontend and its cached witness predictions, and is unsuitable for a full cost-to-capability comparison.
