# Native decoding and Qwen output qualification

The [representation audit](representation-audit.md) found predominantly generic likelihood gains from larger soft prefixes and few exact matches even when Qwen received the solution. This sprint checks two prerequisites for a dynamic graft. The copying assay tests the Qwen output route. The native-head audit tests whether the captured donor state can still be decoded by its own downstream computation. The two assays run with frozen checkpoints.

## Qwen copying assay

The fixed 32-grid panel contains the original ten pilot cases and 22 pseudorandom digit grids from seed 411741. The random grids require only transcription. A condition qualifies at 31/32 exact grids (95% or higher). The two precision runs are assessed separately. Counts are also broken down by the ten pilot and 22 random grids, so the diagnostic can distinguish familiarity with ARC from generic formatting behavior.

The original LRT pipe prompt uses a semicolon as a stop token. Its paired ablation keeps the same input and lets generation stop only on Qwen EOS. Standard chat uses the pinned tokenizer's own non-thinking template. The JSON arm requests a complete array of arrays through that template. The dimension-constrained arm knows the rectangle's shape and forces only separators and stop positions. At each cell it selects freely among the ten color digits. The coordinate arm reads all cells independently from the supplied JSON grid using one-based coordinates and digit-only scores. The dimension constraint qualifies an assisted output route with supplied geometry. The native array contents remain model predictions in every condition.

The row-boundary probe teacher-forces the first correct row and compares the native next-token log probabilities of `|`, `;`, and both EOS spellings. It also records the unrestricted top token. The suffix conditioning stops before the first separator. The oracle's exact-grid result comes from free generation or independently predicted cells.

| Copying condition | bfloat16 pilot exact | bfloat16 random exact | Float32 pilot exact | Float32 random exact |
| --- | ---: | ---: | ---: | ---: |
| LRT pipe, semicolon stop | 1/10 | 0/22 | 1/10 | 0/22 |
| LRT pipe, Qwen EOS only | 1/10 | 0/22 | 1/10 | 0/22 |
| Standard chat, pipe-delimited | 1/10 | 0/22 | 1/10 | 0/22 |
| Standard chat, JSON | 0/10 | 0/22 | 0/10 | 0/22 |
| Supplied dimensions, constrained syntax | 10/10 | 22/22 | 10/10 | 22/22 |
| Independent coordinate queries | 0/10 | 0/22 | 0/10 | 0/22 |

In bfloat16, the LRT prompt with semicolon stopping returned exactly the correct first row and stopped on the other 31 grids. Every attempt emitted a semicolon at its stop. With Qwen EOS alone, the same prompt still reproduced only one grid. In the first-row probe the semicolon was the unrestricted top token on 31/32 grids for both prompt formats. Its mean log-probability margin over the row separator was 6.83 nats with LRT formatting and 7.16 with standard chat. The separate coordinate arm recovered 137/898 cells (15.3%) and zero exact grids.

Float32 replicated the first-row stop pattern and both semicolon argmax counts. The corresponding mean semicolon margins were 6.84 and 7.22 nats. The coordinate arm recovered 138/898 cells (15.4%). Exact-grid counts were identical across precisions in all six generation or coordinate conditions.

The shape-constrained route clears the copy gate in both precisions. It supplies shape and punctuation throughout the sequential copy. Qwen chooses each cell from all ten possible colors. The qualified endpoint is exact color transcription given grid geometry. An autonomous ARC comparison also needs a shape prediction and a stable output contract chosen without the test solution.

## Native donor readout

Capture both the raw final recurrent block output used in the earlier graft and the processed logical loop exit. Reapply the native post-loop blocks 6 and 7, final normalization, and output head to these states. The downstream blocks reuse the original input residuals, attention mask, and grid positions, with their own physical-layer value embeddings. Verify the resulting tensor against the uninterrupted forward pass with zero absolute and relative tolerance. Then remove the full post-loop stack, omit each block in isolation, bypass the final normalization, or run the same native coda from earlier loop exits.

Three separate panels use the existing donor and recipient split. The first is prompt only. The second appends each available native emitted grid as a causal prefix and covers 29 queries. The third uses the reference solutions as causal gold prefixes. Cell accuracy uses top-1 across the entire native vocabulary and only scores positions where the next token is a color. The replay exposes the preceding answer cells during decoding. It does not measure grid reconstruction from a single fixed prompt state.

The reconstructed path reproduced the uninterrupted logits bit-for-bit on the full padded tensors in all three panels. Starting from the raw hook used by the old graft also reproduced the logits exactly at every scored position. The output-position agreements include the query boundary and live positions through the end token. Native completion colors are the donor's own emitted labels. Gold completion colors are the task labels.

| Native readout | Prompt first-token agreement with native | Emitted color top-1 (2,229) | Gold color top-1 (2,747) |
| --- | ---: | ---: | ---: |
| Uninterrupted native forward | 32/32 | 100.0% | 99.0% |
| Reconstructed post-loop blocks, norm, and head | 32/32 | 100.0% | 99.0% |
| Original raw hook through the native downstream path | 32/32 | 100.0% | 99.0% |
| Bypass final normalization | 32/32 | 100.0% | 99.0% |
| Bypass both post-loop blocks | 0/32 | 12.4% | 11.2% |
| Omit post-loop block 6 | 30/32 | 96.4% | 95.8% |
| Omit post-loop block 7 | 28/32 | 97.5% | 96.5% |
| Loop 1 exit through native post-loop blocks | 30/32 | 98.4% | 98.4% |
| Loop 2 exit through native post-loop blocks | 32/32 | 99.1% | 98.7% |
| Loop 4 exit through native post-loop blocks | 32/32 | 99.8% | 98.8% |

The positive control verifies that the original hook is aligned for native decoding given the running prefix. Removing the post-loop blocks broke the first-token prediction on every query, and skipping the final norm moved logits by up to 99.125 while changing only one gold-panel argmax. The 99.0% gold-prefix cell accuracy coexists with 21/32 exact grids in the earlier free-generation replay. Testing an earlier exit's complete-grid accuracy would require its own free-generation replay.

## Capacity and scheduled access

The readout capacity audit keeps the original pooled, full-prompt, and generated-suffix features and widens the learned coordinate readout. It scores fitting and held-out grids at 128 and 384 updates. The full-prompt and pooled loops use the 48 fitting families and the 32 evaluation queries. The suffix arm keeps the 12 fitting cases and 29 evaluation queries with an archived native completion.

The constant-prefix control feeds 32 fixed, reproducibly sampled vectors into the same 396,480-parameter projector used by the prior spatial arm. It receives identical vectors for every puzzle. It uses the prior eight fitting cases, 16 updates, float32 Qwen, and the original free-generation pipe contract. Matching the old contract lets the control address the [earlier likelihood gains](representation-audit.md#structured-graft-results). The qualified shape constraint is reserved for the matched dynamic comparison.

| Readout | Fit grid exact at 128 updates | Fit grid exact at 384 updates | Held-out grid exact at 128 / 384 |
| --- | ---: | ---: | ---: |
| Pooled, width 64 | 0/48 | 1/48 | 0/32 · 0/32 |
| Pooled, width 128 | 1/48 | 4/48 | 0/32 · 0/32 |
| Full prompt, width 64 | 0/48 | 7/48 | 0/32 · 0/32 |
| Full prompt, width 128 | 1/48 | 13/48 | 0/32 · 0/32 |
| Generated suffix, width 128 | 12/12 | 12/12 | 0/29 · 0/29 |

Wider and longer training improved exact reconstruction on the fitting cases. At 384 updates, full prompt states supported better in-sample fitting than pooled states at the same width. The suffix probe fitted every training grid. All readouts stayed at the held-out exact-grid floor. Mean held-out color accuracy given gold shape decreased with longer fitting in all four prompt arms and stayed near 33% in the suffix arm.

The learned constant prefix reached answer NLL **1.179**, with zero exact grids, zero valid grids, and seven capped generations out of ten. This donor-free control scored substantially worse than the matched spatial graft (0.636), the shuffled spatial graft (0.647), and the shuffled resampler (0.596). This tests one donor-free initialization and fitting budget. A more effective generic soft prompt or one that uses the distribution of donor states remains possible. The small matched-versus-shuffled gaps still limit the puzzle-specific interpretation of the earlier grafts.

The scheduled cursor smoke checks access to the same frozen donor during its real autoregressive continuation. It pre-fills native key–value buffers once and consumes one supplied native token at each subsequent tick, recording the recurrent states at loops 1, 2, 4, and 6. In the parity test the cursor consumes its own greedy tokens and follows the normal native coordinate update. The independent reference is the released non-speculative cached generator, with the same identity view. This verifies the donor-side interface for scheduled invocation without training a Qwen router.

The cursor reproduced all four reference token streams through 24 output steps or the native end token. One stream terminated within the cap. After consuming the first generated token, the loop-6 state had moved an average L2 distance of 82.0 from its prefill value across the four cases. The smoke establishes a changing native continuation state that can be exposed at fixed times. It measures parity and availability, with Qwen reading that state reserved for the compute-matched comparison below.

## Controlled next comparison

A recipient experiment should compare a learned constant prefix, matched static states, wrong-puzzle static states, matched dynamic states, wrong-puzzle dynamic states, the donor's own continuation, and a textual solver result. The constant prefix measures generic soft prompting. For every fitted graft, keep the target examples, labels, update budget, interface size, decoder and output contract fixed. A prospective fixed schedule would refresh the recipient-facing state before the first color and after every fourth color. The native cursor would still advance one token for each emitted digit or row separator. Charge these donor calls to the static arms as well, whose recipient-facing state stays at its prefill value. Use the same prefill and native step budget for direct continuation and textual delegation. Keep the target-side output prefix fixed across counterfactual arms for token-level measurements. Exact free-running evaluation lets each arm generate its own prefix.

Conditioning the native cursor on ARC output tokens tests access to the donor's procedure. An input bridge that converts recipient representations into useful native inputs, learned invocation, and language-native abstraction require separate assays. The current panels measure exposed and screened diagnostic performance. Use the [sealed-family protocol](protocol.md#data-and-scoring) for confirmatory capability claims.

## Reproduction

The [previous audit](representation-audit.md#reproduction) supplies the pinned environment, existing split, and native generation ledger. The capacity curves reuse its frozen state cache.

```sh
ARC_PYTHON=runs/emergence/theta-env/bin/python
$ARC_PYTHON -m atlas.glass.arc_oracle_v2
$ARC_PYTHON -m atlas.glass.arc_native_head
$ARC_PYTHON -m atlas.glass.arc_native_head --cursor
$ARC_PYTHON -m atlas.glass.arc_representation capacity
$ARC_PYTHON -m atlas.glass.arc_representation constant-prefix
```

The commands write `arc-oracle-v2-bfloat16.json`, `arc-oracle-v2-float32.json`, `arc-native-head.json`, `arc-native-cursor.json`, `arc-native-capacity.json`, and `arc-procedure-constant-prefix.json` under `runs/glass/`. The public report lists aggregate results. Raw prompts and predictions are reproducible locally.
