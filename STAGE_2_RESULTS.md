# Stage 2 computational transplantation

The binding specialist helped a fresh transformer reach 95% accuracy on a held-out lookup and substitution chain with **7.4% of the scratch model’s estimated integration FLOPs**. Including the specialist’s training raised that share to **22.8%**. A host pretrained on the same primitive data also reached 100% final accuracy. The conversion experiments produced useful specialists, but their estimated cost exceeded training the target architecture directly. [Experiment plan](STAGE_2_PLAN.md)

## 2A. Cross-architecture causal alignment

The adapters learned from 6,144 paired clean activations per seed, drawn at 4, 6, and 8 tokens. Both specialists remained frozen. The activation sites were the Set MLP’s pooled state and the transformer’s final query state, before each model’s readout. At evaluation, a clean swap replaced the recipient’s state with the mapped donor state. For counterfactuals, the adapter mapped the donor’s clean and edited states, and the difference was added to the recipient’s clean state. The test covered query edits and value edits absent from the fitting data.

Mean accuracy at 16 tokens across three seeds, with 1,024 evaluation cases per seed and length.

| Donor → recipient | Adapter | Clean swap | Query edit | Matched value edit | Distractor edit preserves answer |
| --- | --- | ---: | ---: | ---: | ---: |
| Set MLP → transformer | Linear | 97.56% | 65.14% | 88.15% | 100% |
| Set MLP → transformer | Rank 8 | 82.45% | 25.88% | 35.71% | 100% |
| Set MLP → transformer | Nonlinear | 99.97% | 88.54% | 87.66% | 100% |
| Transformer → Set MLP | Linear | 100% | 98.83% | 99.64% | 100% |
| Transformer → Set MLP | Rank 8 | 92.90% | 56.97% | 46.35% | 100% |
| Transformer → Set MLP | Nonlinear | 100% | 99.90% | 99.93% | 100% |

The shuffled controls scored 5.83–6.38% on clean swaps and 0% on both edits in both directions. Leaving the recipient unpatched also scored 0% on query and matched-value edits. Linear and nonlinear transformer-to-Set-MLP adapters cleared the 95% causal gate in every seed. The reverse direction fell short even though the nonlinear adapter nearly perfectly transferred clean states.

## 2B. Progressive conversion

Both directions used the same data within each seed and the same starting weights for the target architecture across conditions. The two-block Network of Theseus variant progressively replaced retrieval and then the readout. Causal alignment added a loss on the change in hidden state between a clean example and its matched-value edit. All conditions saw the same clean and edited labels. Final checkpoints ran entirely in the target architecture.

Each cell shows the mean marginal and total estimated GFLOPs at the first checkpoint reaching 95% clean accuracy on 16-token sequences. Checkpoints were evaluated every 50 updates.

| Condition | Set MLP → transformer | Transformer → Set MLP |
| --- | ---: | ---: |
| Target from scratch | 8.74 / 8.74 | 2.71 / 2.71 |
| Output distillation | 9.41 / 15.61 | 7.46 / 34.38 |
| Representation distillation | 14.23 / 20.43 | 5.32 / 32.24 |
| Progressive replacement | 11.51 / 17.71 | 5.54 / 32.45 |
| Progressive replacement with causal alignment | 14.28 / 20.48 | 6.62 / 33.53 |
| Progressive replacement with an untrained guide | 9.94 / 9.94 | 5.69 / 5.69 |

Final clean accuracies were 98.96–100%. In the converted Set MLP, the causal condition reached 100% on the two-pair query intervention, compared with 93.42% for the Set MLP trained from scratch and 91.80% with the untrained guide. In the reverse direction, the causal condition and scratch both reached 98.70% on the transformer routing intervention. No conversion condition reached the primitive threshold at lower marginal FLOPs than scratch.

## 2C. Expert implantation

A shared transformer controller acted on two successive binding tables and passed its predicted query distribution to the next hop. Lookup used records in key–value order. Single-variable substitution supplied replacement–variable records. All conditions received both candidate orientations and the operation marker, and learned the orientation gate. Training used the final answer as supervision. The held-out order was substitution followed by lookup. Separate splits tested three-hop chains and tables with 15 bindings, up from five or seven in training.

| Condition | Held-out order at step 25 | Held-out order at step 400 | Three hops at step 400 | Larger tables at step 400 | Marginal / total GFLOPs to 95% |
| --- | ---: | ---: | ---: | ---: | ---: |
| Scratch transformer | 6.90% | 90.49% | 87.04% | 84.38% | 40.38 / 40.38 |
| Random frozen expert | 7.23% | 87.11% | 83.07% | 77.02% | Threshold unmet in one seed |
| Random trainable expert | 6.64% | 98.89% | 98.57% | 97.27% | 48.97 / 48.97 |
| Frozen pretrained expert | 99.87% | 100% | 100% | 100% | 3.00 / 9.21 |
| Adaptable pretrained expert | 99.80% | 100% | 100% | 100% | 3.21 / 9.41 |
| Host pretrained on the same data, random frozen expert | 95.77% | 100% | 100% | 100% | 4.04 / 30.96 |
| Expert trained from scratch on the conversion data | 99.35% | 100% | 100% | 100% | 3.00 / 7.10 |
| Expert converted with causal alignment | 100% | 100% | 100% | 100% | 3.00 / 39.93 |

The frozen expert cleared 95% at the first nonzero checkpoint in every seed. The extended scratch runs first cleared it at steps 425, 400, and 325. By step 400, the frozen expert led scratch by 9.51 percentage points and tied the same-data pretrained host. At the 95% threshold, the frozen expert used 74.3% of the same-data host’s marginal estimated compute and 29.7% of its total estimated compute. The directly trained conversion-data expert had the lowest estimated total cost. This experiment tests prescribed chains of lookups and substitutions. The model receives the operation sequence and does not infer the program from examples.

## Reproduce on CPU

```sh
.venv/bin/python -m atlas
.venv/bin/python -m atlas.stage2.alignment
.venv/bin/python -m atlas.stage2.conversion
.venv/bin/python -m atlas.stage2.implantation
.venv/bin/python -m atlas.stage2.implantation --steps 800 --conditions scratch \
  --results runs/stage2/implantation_extended_scratch.parquet
.venv/bin/python -m pytest -q
```

All three experiments used the three atlas seeds and zero cloud GPU time. Parquet tables and the 36 converted and control checkpoints are in `runs/stage2/`. FLOP estimates count dense and attention matrix multiplications, with forward and backward passes accounted for by whether the weights were trainable. They omit elementwise operations, optimizer updates, and evaluation. Total cost adds the estimated source-training and conversion cost where applicable. Training wall time is recorded separately.
