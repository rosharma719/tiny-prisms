# Iteration 6 — Acquiring rules from evidence

The primary target is efficiency of acquiring structure from evidence. The panel-trained alignment can control a known operation. The broader question is whether a shared computation changes how evidence is integrated, how hypotheses are revised, or how quickly a model acquires a new rule. The family matrix provides a reference for how far operation-level representations transfer.

## Primary experiment — Response to new evidence

Create matched contexts with the same query, number of demonstrations, and two candidate rules. Replace an ambiguous anchor with either an informative example or a different ambiguous example. Measure exact query responses at zero through three informative demonstrations and the normalized trapezoidal area under that curve. The number of demonstrations controls evidence cost. The held-out families are unfamiliar to the fitted intervention. The pretrained model's exposure to these operations is unknown.

Apply ACE and pyvene to the response to evidence at loop 4, at query positions. ACE uses the upstream covariance-by-sensitivity extractor. Build its covariance from centered informative-minus-anchor states and its sensitivity matrix from gradients of the target-versus-competitor log-likelihood margin. The DAS gain is trained to raise native target likelihood on informative cases and maintain the unpatched distribution on irrelevant cases. Fit both on three families at a time and test on the fourth.

At evaluation, amplify each recipient's own evidence update. Repeat the complete learning curve and use a separate stress set with one corrupted early example and one truthful one. The informative replacement adds a second truthful example. The ambiguous replacement leaves the evidence tied. Use the same policy when the new example is irrelevant. Compare with matched random directions, full-update gain and an independently sampled opposite-rule donor's evidence update. For ACE, also keep or remove the projected evidence update and test absolute keep/remove interventions. Support for a shared acquisition process requires better responses to informative evidence without a commensurate increase in changed answers under irrelevant evidence. It also requires replication on additional independent families and sites. [Algorithmic Core Extraction](https://arxiv.org/html/2602.22600v3)

## Working hypotheses

| Account | Discriminating prediction |
| --- | --- |
| Specialized skills | Acquisition gains track overlap with previously learned operations. |
| Shared inference process | Intervening on evidence use changes learning curves across unseen families. |
| Computational resources | More recurrence, attention or inference time shifts learning or search performance without a learned intervention. |
| Developmental interaction | Acquiring capability A increases the rate of acquiring a distinct capability B, including on later held-out concepts. |

The first experiments measure within-episode acquisition. A future developmental test will compare compute-matched training sequences on a separately generated operation distribution, control for initial skill overlap, and measure subsequent learning after each acquired capability. A curve shift within one prompt supplies evidence about in-context inference. A durable shift in later learning requires a separate longitudinal experiment. [Skill-acquisition efficiency](https://arxiv.org/abs/1911.01547), [Mutualism](https://pubmed.ncbi.nlm.nih.gov/17014305/), [DreamCoder](https://arxiv.org/abs/2006.08381)

Structure mapping motivates manipulating the use of relational evidence with independent query scenes. Learned counters provide an example of specialized mechanisms emerging through meta-training, and controlled in-context regression provides an example of variable inference procedures within a single transformer. These accounts give complementary benchmarks for a proposed acquisition process. [Thinking as Analogy-Making](https://pmc.ncbi.nlm.nih.gov/articles/PMC12044041/), [Meta-Learning Neural Mechanisms rather than Bayesian Priors](https://arxiv.org/abs/2503.16048), [Transformers as Statisticians](https://arxiv.org/abs/2306.04637)

## 6A. Secondary reference — Causal and geometric transfer

Use the four existing qualified factorial families: panel selection, reflection, quarter-turn and color swap. Counting has no established matched factorial fixture. Keep released mdlARC frozen. Fix the hook to joint prefix positions after recurrent loop 5 and use rank 64 for the individual alignments. Fit separate bases and evaluate all four on all four families. Use independently seeded training and test scenes with the same six factual exact checks as Iteration 5. Test the different-rule, different-answer cell using native greedy decoding. Include equal-rank random, identity and full late state controls. Record every decoded grid.

Compare the bases using principal angles and normalized projection overlap. The chance expectation for two isotropic rank-64 spaces in width 1,024 is 6.25% overlap. Compare the geometry with transfer between families descriptively. Transfer in each direction shares the same geometric comparison.

## 6B. Whole-family holdouts

For the bounded secondary run, hold out reflection and color swap in two separate fits, with the remaining three families equally represented. Use four epochs for the individual bases and two for each multi-family fit. Fix these settings across the secondary folds. Compare individual, shared rank 64, shared rank 32 with a rank-32 family residual, and a context-gated bank of two rank-32 interventions. The residual acts in the complement of the shared space and is available on familiar families. A withheld family uses the shared part alone. The fixed loop-5 hook was motivated by earlier panel experiments. Context gating sees the recipient prefix activation and no family ID.

Test all variants on the frozen test scenes. Report within-family and family-level uncertainty with separate denominators. Reserve the term shared rule mechanism for consistent positive transfer on entire held-out families against matched controls. Reusing a test scene across alignment arms gives a paired observation.

## 6C. Evidence and causal localization

Construct three-hypothesis rotation episodes. All hypotheses agree with an initially rotation-invariant demonstration. A half-turn-symmetric demonstration leaves two candidates. An asymmetric demonstration identifies the target. Compare snapshots at each evidence stage with equal-length ambiguous replacements and a reordered-evidence control. The query is fixed across evidence contexts. Probe all candidate answers at each recurrence depth. Use independent donor query scenes for evidence-state interventions and control for matching an answer by coincidence. Depth-truncated runs use the released shared output layers.

For localization, screen necessity of learned panel coordinates in physical recurrent blocks and of named parameter modules through temporary output suppression. Compare natural factual answers and counterfactual interchange under the same interventions. The frozen checkpoint is restored between arms. Candidate weight modules are a starting point for localization. A causal activation subspace itself supplies no mapping to a weight subspace.

## Qwen qualification

Evaluate the two frozen 1.5B checkpoints on fresh GSM8K and integer MATH-500 questions. Exclude the recorded earlier item IDs. Score four answer labels under a shared prompt and repeat with a fixed rotation of their positions. Compare paired exact accuracy for the primary order and for cases correct under both orders. Measure open-answer accuracy at 512, 2,048 and 8,192 generated tokens on a fixed eight-question subset spanning the five math difficulty tiers and GSM8K. Use one continuation per question, measured at each prefix. Stop on an explicit completed numeric answer, EOS or the model's native limit. Use a generated reasoning prompt for the distilled model and completion mode for the base. Record generated tokens, device token slots and wall time. The full eight-question sweep uses local MLX streaming with the pinned, unquantized checkpoint weights. The PyTorch runner also supports batched verification. Preserve the base checkpoint's native context limit and report cap-limited rows separately. [DeepSeek model card](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B), [Base checkpoint config](https://huggingface.co/Qwen/Qwen2.5-Math-1.5B/blob/main/config.json)

Theta, NoT and SmolLM2 training remain paused. The proposed local ceilings are 3 hours for 6A, 4 for 6B, 4 for 6C, 3 for localization and 2 for Qwen. These are ceilings for the research tasks. The first run is a bounded screen.

## Reproduction

Use the Iteration 5 environment and pinned assets. Results live under `runs/iteration6`. ACE uses commit `527948bb3573199d123d331cb2adc1e54647b317` of the upstream repository. [ACE source](https://github.com/joshseth/cores/tree/527948bb3573199d123d331cb2adc1e54647b317)

```sh
PY=runs/emergence/theta-env/bin/python
git clone https://github.com/joshseth/cores.git runs/iteration6/upstream/cores
git -C runs/iteration6/upstream/cores checkout --detach 527948bb3573199d123d331cb2adc1e54647b317
"$PY" -m atlas.iteration6.evidence_core
"$PY" -m atlas.iteration6.evidence_core --curves-only
"$PY" -m atlas.iteration6.evidence_core --conflicts-only
"$PY" -m atlas.iteration6.align
"$PY" -m atlas.iteration6.revision
"$PY" -m atlas.iteration6.localize
"$PY" -m atlas.iteration6.qwen
uv pip install --python "$PY" mlx==0.32.2 mlx-lm==0.32.2
"$PY" -m atlas.iteration6.inference_budget --backend mlx
```
