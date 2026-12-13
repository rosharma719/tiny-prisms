# Recipient qualification and reasoning dynamics

The prior pilot scored 0/43 for both trained-donor alignment and direct LoRA. This sprint qualifies the recipient and tests where the donor responds to revised evidence. Qwen2.5-0.5B contributes a small frozen check. Qwen training remains conditional. [Transfer pilot](ITERATION_3_TRANSFER_RESULTS.md)

## Recipient qualification

- Fit ordinary ground-truth rank-four LoRA on 32 existing episodes from 16 ARC families. At even epochs, record exact gold-token accuracy and likelihood. Stop on at least 29/32 exact, after 20 passes, or at the one-hour local ceiling. Preserve the checkpoints and update counts.
- Use 16 new queries from those families and 12 ARC-Mini queries from distinct screened families. Include the released MLC grammar as a separate cross-domain diagnostic. Report exact teacher-forced tokens, gold likelihood and terminator accuracy. Run batched greedy decoding on a fixed subset and measure parseable rectangular grids and normalized exact matches.
- Score four same-shape choices by mean negative log likelihood. Distractors come from input copying when compatible, reflection, palette swaps and local cell edits. This is a recognition diagnostic with 25% chance. Some choices can be eliminated by simple cues.
- For a generation-based transfer pilot, require the trained model to clear 29/32 on fit data, six familiar exact answers with a gain of at least three over frozen, and four screened-family exact answers with a gain of at least two. The thresholds are diagnostic choices for this small panel. If this endpoint remains at the floor, gold likelihood and recognition help localize it. Qualify any answer-ranking transfer test separately with a held-out, non-ceiling improvement from ordinary ranking adaptation.
- Compare frozen Qwen on four familiar and four screened ARC queries plus a small MLC subset, with the same prompt and choice construction. This calibration uses the original 0.5B base checkpoint. [Released Qwen checkpoint](https://huggingface.co/Qwen/Qwen2.5-0.5B)

## Frozen donor analysis

Within a two-hour ceiling, run executable RE-ARC verifiers from known donor parent IDs against multiple samples from each ARC-Mini family. Check eight geometric orientations. Report all-input agreements, disagreements, unsupported inputs, and timeouts. Code correspondence and broader semantic equivalences across both training corpora still require review. [RE-ARC verifiers](https://github.com/michaelhodel/re-arc) · [ARC-Mini generators](https://github.com/Omega-Reasoning/ARC-Task-Generators-Inventory)

Within four hours, trace mdlARC at all six recurrent exits. Compare original and recolored scenes, independent draws from the same generator, changed output rules with fixed inputs, and different generators. The causal edit holds the query and its answer prefix fixed up to the first differing output color. Patch the corresponding demo tokens, query tokens, or both across early, late, or all loops. Use identity and per-token norm-matched noise controls. Compare consistent demonstration edits with a contradictory first or last demonstration. A large patch effect shows causal influence at the patched positions. Broad replacement can also relay low-level color evidence, so a stronger abstraction claim requires an intervention that generalizes across independent scenes and survives a matched control for color and shape.

## Conditional experiments

| Experiment | First comparison | Local ceiling |
| --- | --- | ---: |
| Counterfactual distillation | Matched ordinary supervision, ground-truth evidence edits, ordinary output distillation, and donor response-to-edit distillation. Match edits, tokens, updates, and deployed adapter budget. Measure response shifts and exact answers on held-out paired families with the donor disconnected | 4 hours |
| Trajectory, uncertainty and curriculum transfer | Use distinct controls after a positive recipient assay. Trajectory alignment matches temporal structure, uncertainty distillation matches alternatives, and curriculum comparison matches total data and compute across orderings | Subsequent protocol |
| Theta optimization geometry | Adapt one pretrained block by dense gradients, LoRA, a PCA basis, and changes through the frozen Theta decoder. Match generalization accuracy and record forward, backward, decoder, and preprocessing cost. Start from the same pretrained block on a task with a validated adaptation curve | 2 hours |
| Qwen confirmation | Repeat the qualified comparison after positive recipient controls and independent validation | Conditional |

Use exact-answer learning curves and compute-to-matched-generalization accuracy for economic claims. State similarity and reconstruction fidelity are secondary diagnostics.
