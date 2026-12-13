# Iteration 4 — Language-native induction and causal rule transfer

The language-native pilots remained below qualification for subsequent-learning experiments. The frozen mdlARC factorial supplied evidence that a late trajectory patch can make a different scene follow the donor's selection rule. The effect was partial and was tested on a narrow rule family. [Methodology](language-induction-methodology.md)

## Language-native baselines

These experiments adapt pretrained checkpoints using ordinary answer supervision. The adaptation episodes randomize input names, output labels, opaque operators, and their compositions. The four test operators stay out of fitting. For each test query, the query and answer stay fixed across 1, 2 and 4 demonstrations. Training uses released Procedural Pretraining sequence generators. The test uses the released MLC interpreter for repetition and wrapping, plus rotation and dropping. The separate MLC check uses a released grammar, and the Reasoning Gym check is explicit word reversal in a different format. [Procedural Pretraining implementation](https://github.com/zlshinnick/procedural-pretraining) · [MLC](https://github.com/brendenlake/MLC) · [Reasoning Gym](https://github.com/open-thought/reasoning-gym)

| Recipient | Familiar rules, frozen → adapted | Withheld rules, frozen → adapted | Withheld-rule mean NLL, frozen → adapted |
| --- | ---: | ---: | ---: |
| SmolLM2-135M | 0/96 → 2/96 | 0/96 → 0/96 | 2.041 → 1.808 |
| Qwen2.5-0.5B | 0/48 → 0/48 | 0/48 → 2/48 | 2.040 → 1.821 |

The exact metric requires the canonical answer token sequence, including its terminator. Counts pool repeated queries at three evidence levels, so the denominators are episode-by-evidence trials. Both adapted models scored zero on the separate eight-trial MLC and eight-example Reasoning Gym checks. Both also scored zero on the short greedy subsets of familiar and withheld rules. SmolLM2 used 368,640 adapter parameters and saw 33,628 tokens in 60 CPU updates. Qwen used 442,368 adapter parameters and saw 28,836 tokens in the same number of updates. The pilots changed answer likelihood without establishing a repeatable exact-accuracy gain for induction. These held-out rules also differ in output-length behavior, and the pilot does not isolate that factor.

## Matched math checkpoints

DeepSeek identifies Qwen2.5-Math-1.5B as the parent of DeepSeek-R1-Distill-Qwen-1.5B. The verified tensors align across the 28 transformer blocks, and the tokenizers agreed on the paired GSM8K prompts. The parent ties its output head to its embeddings. The distilled model adds an untied output head. Its context and special-token configuration also differs. The delta audit excludes the embeddings and output head. Release files, revisions, and checksums are in the asset lock. [DeepSeek model card](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B) · [Parent checkpoint](https://huggingface.co/Qwen/Qwen2.5-Math-1.5B) · [Asset lock](../../configs/iteration3_assets.json)

| Condition | GSM8K four-choice accuracy | Mean choice NLL |
| --- | ---: | ---: |
| Parent | 7/24 | 1.224 |
| Distilled | 8/24 | 1.531 |
| Distilled with early updates reverted | 9/24 | 1.294 |
| Distilled with middle updates reverted | 9/24 | 1.397 |
| Distilled with late updates reverted | 5/24 | 1.452 |
| Distilled with half the late update kept | 7/24 | 1.451 |

Both untouched checkpoints solved 3/4 in the greedy GSM8K calibration at a 224-token cap. The compared block updates had relative Frobenius norms of 7.29%, 17.84%, and 18.27% for the early, middle, and late groups. Removing the late update affected choice accuracy in this slice. The model pair itself had little separation on this metric, and its mean choice likelihood favored the parent. The ablations keep all other distilled weights, including its output head. [GSM8K](https://huggingface.co/datasets/openai/gsm8k)

The independent MATH-500 integer-answer panel gave **1/12 exact for each checkpoint** at a 576-token cap. The parent produced one parseable final answer and the distilled checkpoint produced three. The small local checks establish checkpoint compatibility and provide candidate ablations. They did not qualify a measurable reasoning advantage at these inference budgets. [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500)

### Theta delta diagnostic

The selected late key projection is a 256 × 1,536 tensor in layer 23. Theta encoded both endpoints and added the decoded difference to the exact parent tensor. The delta used 262,144 latent scalars. Rank-146 SVD used 261,632 scalars to represent the directly computed weight update.

| Update in the distilled model | Relative delta reconstruction error | Cosine with true delta | GSM8K choice accuracy |
| --- | ---: | ---: | ---: |
| True update | 0% | 1.000 | 8/24 |
| Removed update | 100% | — | 9/24 |
| Theta latent displacement | 134.5% | 0.465 | 8/24 |
| Scalar-budget-matched SVD | 35.3% | 0.935 | 8/24 |

SVD kept 22.2%, 45.9%, 63.3% and 87.5% of delta energy at ranks 8, 32, 64 and 146. The two Theta round trips took 5.39 seconds on CPU, excluding pipeline loading and layer-description preparation. SVD took 0.031 seconds. Theta reconstructed this delta less faithfully at the matched coefficient budget. Removing the exact update from the selected tensor did not harm this tiny behavior check, so its accuracy results provide little evidence on preserving a meaningful gain.

## mdlARC factorial

The recipient case contains two distinct panels, A and B. Demonstrations initially teach selecting A’s position. The donor demonstrations can teach the same position or the other position. The donor's correct query panel can be A or a third, distinct panel C. The decisive case changes both the rule and the answer. A rule transfer then predicts B, whereas copying the donor query answer predicts C. All outputs share dimensions.

Nine of 12 cases passed qualification. The unpatched model solved both coherent recipient rules and all four donor fixtures on those cases. This is a conditional intervention analysis. The controls and active condition use matched token positions at loops five and six. Noise has the same per-token perturbation norm.

| Donor rule | Donor answer | Rule-consistent candidate won | Noise | Identity |
| --- | --- | ---: | ---: | ---: |
| Same | Same | 9/9 | 9/9 | 9/9 |
| Same | Different | 8/9 | 9/9 | 9/9 |
| Different | Same | 8/9 | 1/9 | 0/9 |
| Different | Different | 8/9 | 1/9 | 0/9 |

The stronger cached greedy check on the different-rule, different-answer cell yielded **4/9 exact donor-rule answers**, versus **1/9** for noise and **0/9** for identity. No patched output copied the distinct donor answer. Five patched outputs fell outside the three designated answers. This shows that the patch can change which panel is read in a different scene, with an accuracy cost. It leaves open how broadly the mechanism applies beyond matched selector tasks and which individual states are sufficient.

An independent seed range yielded nine more qualified cases out of 12. Exact donor-rule greedy answers were **2/9** with the patch and **0/9** with either control. Across both seed ranges, the patch produced **6/18** exact donor-rule answers, matched noise produced **1/18**, and identity produced **0/18**. None of the 18 patched outputs copied the distinct donor answer. Twelve fell outside the three designated answers. The result warrants a rule-following interpretation for the successful cases, with limited reliability and scope.

## Reproduction

From the repository root, use the environment in the [laptop sprint](donor-replay.md). Install the pinned Reasoning Gym checkout as a package since its imports use its documented dependencies.

```sh
runtime=runs/iteration3/venv/bin/python
python3 -m atlas.iteration3.assets
uv pip install --python "$runtime" ./runs/iteration3/upstream/reasoning-gym
"$runtime" -m atlas.iteration4.induction
"$runtime" -m atlas.iteration4.induction --model qwen-calibration
"$runtime" -m atlas.iteration4.paired weights
"$runtime" -m atlas.iteration4.paired behavior
"$runtime" -m atlas.iteration4.paired math500
"$runtime" -m atlas.iteration4.paired_theta prepare
"$runtime" -m atlas.iteration4.paired_theta probe
"$runtime" -m atlas.iteration4.factorial
"$runtime" -m atlas.iteration4.factorial --validate-greedy
"$runtime" -m atlas.iteration4.factorial --seed 720704
"$runtime" -m atlas.iteration4.factorial --seed 720704 --validate-greedy
```

Run data and local adapters are under `runs/iteration3/language-native/`. The experiments used local CPU and Apple GPU compute.
