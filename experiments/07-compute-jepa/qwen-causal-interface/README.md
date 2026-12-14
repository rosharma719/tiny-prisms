# Qwen causal-interface qualification — 2026-12-14

**Status: implementation and CPU smoke passed; no pretrained Qwen run.** This environment has 4 effective CPU cores, a 4 GiB cgroup memory limit, no CUDA/MPS, no Transformers package, no local Qwen checkpoints, and Hugging Face DNS resolution fails. The small random causal transformer used in `--smoke` is strictly a test double, not a scientific teacher. No claim of Qwen transfer, trained JEPA, or novel operation-family acquisition follows from the smoke.

## Motivation and change from previous grafts
The repository's `experiments/05-arc-graft/operation-transfer.md` reports that the older Qwen graft did not fit its own training cases even at 1,024 updates. Do not train another global encoder until we qualify an actual local computational interface. This pilot uses constrained two-hop random-map reasoning on Qwen; it tests whether a prefix state can carry an intermediate value, whether transferring that state causes the right counterfactual, and whether a frozen recipient can acquire the interface with less supervision. Random instance maps are new, but the algorithm family is familiar; this is not the final new-operation acquisition benchmark.

## Task and intervention
For a base prompt with maps f and g and start s, the required output is g(f(s)). A donor uses the same first map, a different start r, and an independently sampled second map d. Its answer d(f(r)) is required to differ from both the base answer and the desired counterfactual g(f(r)). A third ordinary prompt substitutes r into the base context. The capture point is the last token of a prefix containing f and s (or r) and an instruction to apply f, **before** g or d is seen. Donor and counterfactual prefixes are identical. A layerwise causal prefix-isolation check verifies that these states do not depend on later tokens (tolerance 0.05 absolute for native low-precision runs). Replace the base marker residual with the donor marker residual at the selected layer, then run the remainder of the original base prompt. The correct alternative is g(f(r)), not the donor's final answer. The teacher scan selects from three relative depths on calibration only; clean base/donor/counterfactual candidate accuracy must each be at least 90%, joint correct-clean/correct-edit accuracy at least 70%, and sham agreement at least 99%. These are proposed preflight thresholds, not previously established results. If a teacher fails, the script stops instead of training an unqualified recipient.

Use native causal masks and native Qwen transformer blocks. Only selected marker activations and six answer logits per example are retained. The full vocabulary distribution is not evaluated: the experiment is constrained six-choice classification rather than free language generation. Input prompts are tokenized as prefix and suffix separately to identify the exact marker. Base prompts are checked for disjointness across calibration, training and held-out splits; semantic novelty beyond new instance mappings is not asserted. No target answer is inserted in the prompt.

## GPU protocol
Install PyTorch and a Qwen3-compatible Transformers release (e.g. `transformers>=4.51`); use local model snapshots. CUDA and MPS paths are implemented but untested here. Existing Tiny Prisms recipient path is normally `runs/glass/upstream/qwen3-0.6b`; point teacher to an independently available Qwen3-1.7B or 4B snapshot (or a task-qualified fine-tuned checkpoint). Start by qualifying the same local Qwen3-0.6B model as a teacher for interface debugging if no larger checkpoint is available; same-model qualification is not education. Teacher and recipient are loaded sequentially. BF16 on CUDA/MPS, FP32 CPU, frozen native model, SDPA. Token compatibility is checked; this initial runner does not handle unrelated tokenizers. On OOM reduce batch size to 1 or use a smaller teacher. No exact GPU time or memory measurement yet.

```sh
python qwen_gate.py --teacher /path/to/qwen3-1.7b --recipient /path/to/qwen3-0.6b --device cuda --preflight-only --out runs/qwen/preflight.json
python qwen_gate.py --teacher /path/to/qwen3-1.7b --recipient /path/to/qwen3-0.6b --device cuda --seed 17 --steps 250 --batch 4 --out runs/qwen/s17_250.json
# Repeat for seeds 18,19 and 1000 steps; compare acquisition curves at matched budget.
```

On Apple Silicon use `--device mps` (GPU dtype and memory may require adjustment). Do not interpret an unqualified teacher or a recipient that fails to fit as evidence against the abstraction hypothesis. Rank 64 and latent width 32 are initial design choices. The adapter is a two-linear residual bottleneck at the marker (not LoRA merged into Qwen weights), with a latent readout branch. PCA on teacher training markers provides an initial alignment target; this is not a learned JEPA, and does not assume native coordinates align. The recipient layer is selected at corresponding relative depth, not separately optimized. No donor model is needed for recipient inference, apart from computing a recipient donor prompt for causal evaluation. 

| Arm | Natural base/donor/input-edited teacher probabilities | Aligned passive marker trace | Teacher internal-patch probabilities |
|---|---|---|---|
| behavior | yes | no | no |
| trace | yes | yes | no |
| causal_behavior | yes | no | yes |
| causal_trace | yes | yes | yes |

The first two arms have equal number of student forward calls, as do the last two. The causal pair receives an additional internal intervention and forward call; do not directly claim an information-matched gain versus the natural pair. The same adapter parameterization is used in every arm; its bridge head has no loss in behavior arms and is not a learned alignment there. Logs include train update counts, measured wall times, forward example counts (excluding evaluation), fitting/held-out fidelity and adapter checkpoints. FLOPs, matched compute-to-threshold, longer-budget calibration learning curves, recipient causal shuffling and unrelated-task retention are not implemented yet. This is a qualification runner rather than the full acquisition experiment.

## Fidelity readouts
- Functional: teacher and recipient exact candidate-choice accuracy on base, donor and natural input-edited cases; teacher agreement, both fit and held-out. Compare frozen recipient.
- Representational: training-only PCA and ridge probe of the intermediate symbol in the teacher and recipient marker; bridge prediction R² versus held-out aligned teacher latent. Probe scores alone do not establish causal use; R² is meaningful primarily in trace-supervised arms.
- Causal: actual internal substitution, gold correct alternative, donor answer rate, base answer rate, changed decisions, correct-and-changed from correct base, conditional correct alternative, teacher edit agreement, sham. Teacher also receives mismatched donor control. Evaluate these separately, not a single aggregate score.

If qualified, next add persistent variable slots and action-conditioned cross-view latent prediction over selected causal states, then compare against this direct trace-distillation baseline. Do not add JEPA complexity unless this simpler interface works. Next benchmark must hold out entire operation families, not just map instances; add actual learned teacher operations, intervention locations, size/depth extrapolation, and a recipient-independent new operation compiler. 

## Executed smoke
`python qwen_gate.py --smoke --out smoke.json` and `python qwen_gate.py --smoke --preflight-only --out preflight_smoke.json` both completed; Python compile passed. 6 calibration / 12 training / 6 test cases, four arms × 2 steps, 428 adapter parameters per arm. Prefix isolation error exactly zero at both scanned layers, 100% sham agreement in all four recipient arms. Base parameters had no gradients. Random model accuracy is meaningless and is retained in the raw JSON only for debugging. No pretrained weights or GPU runtime used. The smoke deliberately bypasses the preflight teacher-quality gate so every branch of the code can run; real mode does not bypass it. No repository mutation in this turn.
