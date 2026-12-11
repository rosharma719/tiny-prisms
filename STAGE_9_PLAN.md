# Stage 9 plan (retrospective)

> **This document was written after Stage 9 ran.** It was not preregistered. It reconstructs the design from the code in `atlas/stage9/`, the outputs in `runs/stage9/` and [STAGE_9_RESULTS.md](STAGE_9_RESULTS.md), so the record has a plan for every stage. Where a choice was made after seeing data, this document says so.

## Motivation

Stage 8 found no task that a large model solved reliably and a tuned small model did not. Fixed narrow training was the cheapest route to the F7 gate, and the F11 follow-up failed for every method, including full fine-tuning. A small-to-large transfer comparison therefore needed a benchmark with a demonstrated capacity gap first. Stage 9 was a qualification test for that benchmark, not a transfer experiment.

## Design as executed

| Element | As run |
| --- | --- |
| Tasks | **A**: solve a·x + b = y over F11. **B**: forward-chain an implication graph given verified local premises. **C**: the same graphs with raw equations; target is the full set of witnesses x for which the goal follows. |
| Test structure | Matched pairs: one provable claim and one unprovable claim differing by one algebra edit or one logic edit. Train on 3–4 step proofs, test on 4–5 step proofs. 4 test cells, 128 pairs each. |
| Model | One graph reasoner, 6 propagation rounds; width varies only the number of state channels (8, 16, 48). |
| Training data | A fresh procedurally generated batch every update (no fixed training set). |
| Optimizer | AdamW, PyTorch default weight decay 0.01. |
| Raw-equation screen | Widths 8/16/48 × learning rates 0.003/0.008, seed 0, 1,100 updates, validation every 100 updates. |
| Confirmation | Width 48 at the validation-selected rate (0.003), seeds 1 and 2, separate test suite. |
| Primitive controls | A and B at widths 8 and 48, three seeds, 1,500 updates. |
| Witness controls | Exact witnesses, and frozen Stage 5 F11 specialist witnesses, fed to widths 8/16/48. |
| Primary metric | Paired exact proof accuracy in the worst of the four test cells. |
| Gate | ≥ 90% worst-cell paired accuracy for the wide model, and a ≥ 10-point gap over the narrow model, before any transfer comparison. |

## Decisions made after seeing data

- The witness-control diagnostic was added after the raw-equation wide model failed the gate. It was not part of an advance plan.
- Confirmation used seeds 1 and 2 only; seed 0 was used for rate selection.
- Training length (1,100 updates for C) and weight decay were not varied. The results file attributes the failure to learning, but the raw algebra heads "did not master the affine grid under the tested training schedule", so the duration and regularization explanations were not ruled out. The [extended diagnostic in ITERATION_2_PLAN.md](ITERATION_2_PLAN.md#1-extended-stage-9-diagnostic) tests them.

## Outcome

The wide raw-equation model did not qualify (3–6% worst-cell paired accuracy). With witnesses supplied, the 16- and 48-channel models both passed. The transfer comparison did not run, and iteration 1 closed at this gate. Tag: `iteration-1-final`.
