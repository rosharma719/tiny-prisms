# Iteration 4 — Language-native induction and compatible reasoning updates

The experiments compared language-native rule induction, shared-block checkpoint deltas, and causal rule transfer in frozen mdlARC. [Recipient diagnosis and trajectory results](recipient-and-recurrence.md)

## Released checkpoint pairs

| Pair | Comparison | Scope |
| --- | --- | --- |
| Qwen2.5-Math-1.5B → DeepSeek-R1-Distill-Qwen-1.5B | Documented base and reasoning-distilled checkpoints with aligned transformer blocks. The base ties embeddings and output weights, while the distilled checkpoint stores a separate output head. Confirm compatible token IDs on each paired prompt | Local behavior and shared-block update analysis |
| Existing SmolLM2-135M and Qwen2.5-0.5B → local procedural adapters | Test whether a language-native task can qualify ordinary learning. Familiar and held-out operator families separate task acquisition from induction transfer | Local LoRA baselines |

The asset lock records release revisions and checksums. Common transformer tensor names and shapes permit direct deltas without aligning neurons between unrelated models. The untied output head and differing special-token behavior are handled separately. [DeepSeek model card and parent model](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B) · [Qwen math base](https://huggingface.co/Qwen/Qwen2.5-Math-1.5B) · [Recurrent checkpoint family](https://github.com/mcleish7/retrofitting-recurrence)

## Baselines and measurements

| Experiment | Protocol |
| --- | --- |
| Language-native induction | Use released Procedural Pretraining sequence generators, released MLC interpretation, and a Reasoning Gym format check. Train on identity, reversal, sorting, and first-occurrence deduplication. Withhold repetition, wrapping, rotation, and dropping. Randomize atomic names, output labels, operator names, and composition. Evaluate matched queries as evidence increases |
| Paired behavior and weights | Compare a fixed GSM8K forced-choice slice and matched greedy generation. Measure update norms, remove early, middle, or late block updates, and retain half of the late-group update. Use an integer-answer MATH-500 slice with a higher matched generation cap as a separate calibration point |
| Theta | Measure the selected late key-projection delta. Add the difference between the two Theta decodings to the exact base tensor and compare with SVD at a matched scalar budget. Score inside the released reasoning checkpoint. A single-tensor functional claim requires a meaningful effect from removing the true tensor update |
| mdlARC factorial | Use a frozen left/right or top/bottom selector. Independently vary donor rule and donor answer. A decisive condition has three distinct grids for original-recipient answer, donor answer, and donor-rule answer on the recipient scene. Run late demonstration-plus-query patches, identity and norm-matched noise. Require both coherent recipient rules and all donor fixtures to solve before scoring interventions. Check native cached greedy outputs in the decisive condition |

[Procedural Pretraining](https://github.com/zlshinnick/procedural-pretraining) · [MLC](https://github.com/brendenlake/MLC) · [Reasoning Gym](https://github.com/open-thought/reasoning-gym) · [Theta](https://github.com/weightspacelabs/theta)
