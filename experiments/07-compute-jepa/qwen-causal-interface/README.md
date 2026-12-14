# Qwen causal interface — revised qualification protocol

This revision supersedes the runner in the original reproduction archive, retained for provenance. Original methodological description remains in the previous commit. No pretrained Qwen result yet; CPU random-model smoke tests only.

## Local preflight (no training)
Use the existing Qwen2.5-1.5B teacher and Qwen3-0.6B recipient, or Qwen3-1.7B if available. Wait until Gate 1 releases the Mac GPU; do not disrupt ongoing jobs. Both models loaded sequentially, each with its own tokenizer and answer IDs. Same checkpoint path is rejected unless explicitly allowed for debugging. Distinct paths alone do not prove distinct checkpoint contents: record checkpoint revisions/hashes locally.

```sh
python qwen_gate.py --teacher /path/to/qwen2.5-1.5b --recipient /path/to/qwen3-0.6b --device mps --batch 1 --preflight-only --out runs/qwen/preflight.json
```

The preflight screens three teacher depths using calibration only (clean accuracy >=90%, joint clean/correct edited output >=70%, sham >=99%). If calibration passes, it also reports held-out teacher fidelity and frozen recipient functional/causal fidelity, then stops without training. If the recipient already solves the task, this is interface qualification only; it cannot establish new capability acquisition. Select a harder or genuinely novel family on validation data before a transfer claim. Different checkpoint sizes are preferred. Native models must be qualified; the teacher's donor answer differs from the recipient counterfactual, and the captured prefix precedes the second map. A whole residual patch can transmit multiple variables, so the intervention is evidence for this interface, not unique localization of a variable.

## Matched comparison
Run the same command without --preflight-only and with --steps 250 or 1000, separate output paths and seeds 17/18/19. Real training stops if the held-out teacher does not pass the predeclared qualification bars. (Use a separate untouched confirmatory split for later model selection.)

| Arm | Supervision | Interface |
|---|---|---|
| frozen recipient | none | native |
| gold_adapter | task labels only | same residual bottleneck |
| gold_lora | task labels only | standard low-rank update of selected MLP down projection |
| behavior | teacher natural candidate probabilities | same residual bottleneck |
| trace | behavior + teacher PCA marker traces | same residual bottleneck |
| causal_behavior | behavior + teacher edited candidate probabilities | same residual bottleneck |
| causal_trace | trace + teacher edited candidate probabilities | same residual bottleneck |

The two gold controls do not use teacher targets in their training loss; the layer choice and nominal bottleneck budget are shared, and evaluation uses common teacher reference. LoRA rank is rounded to nearest feasible parameter budget and actual count is logged; it acts across positions, unlike the marker adapter. Match training examples and report forward calls and measured time, not a claim of equal FLOPs. Causal arms use an extra forward, so trace vs causal-trace is not automatically compute matched. Compare at fixed updates and at matched forward count/time; for a stronger control add an extra natural forward to trace-only. Causal-trace must beat trace distillation at matched cost and fidelity, not just frozen recipient. Functional, representational and causal measures remain separate. Restricted candidate-choice task; no free generation or novel operation-family claim.

## Executed checks
`python qwen_gate.py --smoke --out smoke.json` and `python qwen_gate.py --smoke --preflight-only --out preflight_smoke.json` succeeded on CPU. Random toy model is not scientific evidence. No CUDA/MPS/real tokenizer or pretrained checkpoint tested.
