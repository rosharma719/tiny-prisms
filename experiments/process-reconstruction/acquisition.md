# Acquiring compare-exchange

The [reconstruction pilot](README.md) reached 96.4% on held-out compositions of familiar primitives and 39.8% on programs containing a primitive absent from training. This experiment starts from the same compiler and asks how much standalone evidence is needed to add compare-exchange.

## Design

Each support bank contains three adjacent compare-exchange operations, one per possible adjacent pair of cells. Each budget supplies 4, 12, or 32 observations per operation. An observation contains one ordinary transition and one transition from a one-cell edit. Initial and edited states come from the 500-state training partition. The support banks are nested across budgets. All adaptation methods at a given seed and budget receive the same bank.

The encoder consumes each primitive's evidence independently. It receives the same evidence in all three slots and emits the middle code. At evaluation, the graph hypernetwork compiles one set of transition weights per primitive. A program runs the weights in its specified order. Primitive identities and program order are supplied. No method sees a composed teacher for the acquisition evaluation.

| Method | Parameters fitted |
| --- | --- |
| Frozen compiler | None. The encoder still reads the new primitive's support bank. |
| Latent optimization | Three separate 32-dimensional offsets to the compare-exchange codes. |
| Encoder update | Final projection of the process encoder. |
| Weight adapter | Rank-four linear residual on the generated graph weights. |
| Full fine-tuning | All encoder and hypernetwork parameters, initialized from the pretrained compiler. |
| Full retraining | All encoder and hypernetwork parameters, randomly initialized and trained for the original pretraining budget. Run at 32 observations. |

The model-update arms replay fresh original-family training episodes. They reuse the fixed novel support examples and never sample additional compare-exchange labels. The latent-only arm leaves the compiler weights fixed and applies its offsets only to compare-exchange. This experiment uses the graph target throughout adaptation.

We test each acquired primitive directly on all 125 withheld array states, then compose it between two familiar operations without providing composed observations. We also score the subset of complete programs where replacing compare-exchange with a no-op would change the final output. Within that subset, we separately count cases whose intermediate compare-exchange input never appeared in the corresponding support bank. The retention assays replay the original observation interface on familiar programs and on the paired causal method-identification task.

## Acquisition results

Across three seeds, each budget contributes 18,432 evaluation queries over held-out compositions. On 6,469 of those queries the compare-exchange step changes the final answer. The first three result columns score that same subset at each support budget. The last three columns report retention or exclude states seen during acquisition, using the 32-observation models.

| Method | Compare matters, 4 | Compare matters, 12 | Compare matters, 32 | Compare matters on unseen intermediate states, 32 | Familiar exact, 32 | Causal pairs exact, 32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen compiler | 9.1% | 15.6% | 11.3% | 11.3% | 96.8% | 85.1% |
| Latent optimization | 33.4% | 43.0% | 48.2% | 46.8% | 96.8% | 85.1% |
| Encoder update | 30.5% | 45.1% | 50.8% | 49.2% | 97.7% | 92.2% |
| Weight adapter | 30.4% | 73.7% | 93.4% | 92.8% | 98.6% | 89.6% |
| Full fine-tuning | 44.8% | 79.6% | 96.0% | 95.6% | 99.6% | 94.6% |
| Full retraining | — | — | 97.0% | 96.7% | 94.0% | 88.0% |

At 32 observations, the weight adapter reached 93.4% with 120 updates, compared with 97.0% after 1,600 updates from random initialization. Full fine-tuning scored 96.0% with 120 updates and scored highest on both retention assays. On withheld standalone states where a swap was required, the adapter scored 92.8%, full fine-tuning scored 96.2%, and latent optimization scored 42.4%. Latent optimization preserved familiar behavior exactly by construction, with active-composition accuracy ranging from 26.2% to 60.6% across seeds at 32 observations.

The held-out composition result tests execution from separately encoded primitives with the program order supplied. Automatic discovery of that order, variable-length methods, and transfer to CLRS remain separate experiments.

## Reproduce

```sh
.venv/bin/python -m atlas.process.acquisition
.venv/bin/python -m atlas.process.causal_ablation
.venv/bin/python -m pytest -q
```

The acquisition runner writes per-seed counts to `runs/process/acquisition.json`. The causal ablation writes to `runs/process/causal-ablation.json`.

## Causal controls

The paired assay crosses available support evidence with the training objective. One axis gives the encoder either ordinary traces or ordinary traces plus intervention effects. The other adds local intervention and continuation losses to the usual output and trace losses. The random-init causal distillation control fits graph and MLP weights separately for each program. It sees the same ordinary traces and edited transitions as the full compiler.

The exploratory ablation used seed 44 and 1,024 paired queries. Both members must produce their own correct answer after the same state edit.

| Support evidence | Intervention training loss | MLP pairs exact | Graph pairs exact |
| --- | --- | ---: | ---: |
| Ordinary traces | Off | 0/1,024 | 0/1,024 |
| Ordinary traces | On | 0/1,024 | 0/1,024 |
| Traces and intervention effects | Off | 644/1,024 (62.9%) | 732/1,024 (71.5%) |
| Traces and intervention effects | On | 769/1,024 (75.1%) | 813/1,024 (79.4%) |
| Per-program causal distillation | Trains directly on the same edited transitions | 17/1,024 (1.7%) | 344/1,024 (33.6%) |

The trace-only inputs coincide within each pair, so both models generate the same weights for the two conflicting answers. Intervention evidence alone let the compiler recover many of the paired responses. Adding intervention losses improved both architectures in this run. The per-program control uses 80 updates and the compiler benefits from pretraining. These figures compare exact accuracy at the specified support and optimization budgets.
