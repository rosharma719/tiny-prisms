# InterpBench inventory (partial, read from the cloud sandbox)

Read on 2026-12-14 from the rendered `benchmark_metadata.json` of the Hugging Face repo `cybershiptrooper/InterpBench` through a web reader. The sandbox itself cannot download from Hugging Face (blocked by its network policy), so only the first part of the file was visible: **40 entries out of the 86 models the InterpBench paper reports** (38 Tracr-derived, plus the two IOI variants). The Hugging Face folder listing showed at least 50 case folders before it was cut off. `atlas/computejepa/inventory_from_source.py` completes this table on a machine that can download the repo; it is untested against the real files.

## What each case ships

- **SIIT-trained weights: yes, on Hugging Face.** Every case lists four files: `ll_model.pth` (trained weights), `ll_model_cfg.pkl`, `edges.pkl` (the circuit), `meta.json` (training arguments).
- **Compiled Tracr weights: not shipped.** They must be recompiled from each case's RASP program in the InterpBench code repository, with Tracr installed (Tracr is not on PyPI). The circuits preprint below reports that 1 of 30 TracrBench programs it tried did not compile within its time limit, so "obtainable" needs a compile check per case.
- **RASP primitives per case: not visible here.** `family` below is a guess from the one-line task description; the source parser replaces it.

## Key counts (from the 38 Tracr entries seen)

- **Tiny element-wise lookups dominate.** 23 of 38 have a residual stream of width 4 and about 520 parameters; 24 of 38 are one-token maps (square root, increment, primality, sign, clip, ...) that need no information from other positions.
- **Only 14 of 38 move information between positions** (counting 4, positional 7, numerical aggregate 3). These are the only cases where "composition of primitives" has much content.
- **Sizes:** largest Tracr case seen is case 39 (2 layers, width 120, context 60, about 355k parameters); next is case 21 (4 layers, width 50, about 121k).

## Released data checked

- **InterpBench (NeurIPS 2024 datasets track, arXiv 2407.14494):** 86 models = 85 Tracr-derived (59 on TracrBench programs, 26 GPT-4 generated) + IOI. Weights on Hugging Face (CC-BY), code on GitHub (MIT). Training: SIIT, Adam lr 1e-3, batch 512, until 100% interchange and strict-interchange accuracy, 1 to 8 hours per model on one RTX A6000.
- **TracrBench (arXiv 2409.13714):** 121 programs (20 prompt examples, 101 test). The paper says both RASP programs and compiled transformers are provided; no download URL is given in the paper.
- **"Can Graph Learning Learn Circuits?" (arXiv 2608.08536):** does not use the name "AdditionalTracrBench". It adds **8 TracrBench-derived cases** to InterpBench (from 30 candidates: 21 failed a reconstruction check, 1 did not compile), trained with InterpBench's SIIT procedure. Code is released; the paper mentions no separate data release for the 8 cases, so they would have to come from its code repository.
- **Neural decompiling corpus (1.6M programs):** not checked; availability still unverified.

## Case table

| case | task | layers | width | heads × head width | MLP | context | outputs | ~params | family (guess) |
|---|---|---|---|---|---|---|---|---|---|
| 52 | Square root of each element | 2 | 4 | 4×1 | 16 | 10 | 11 | 552 | elementwise_map |
| 7 | Count of each token's occurrences | 2 | 17 | 4×4 | 68 | 10 | 10 | 7497 | counting |
| 13 | Trend of numeric tokens (increasing/decreasing/constant) | 2 | 20 | 4×5 | 80 | 10 | 3 | 10280 | positional |
| 63 | Count of elements less than each element | 2 | 24 | 4×6 | 96 | 10 | 10 | 14808 | counting |
| 60 | Increment each element by 1 | 2 | 4 | 4×1 | 16 | 10 | 11 | 552 | elementwise_map |
| 29 | Abbreviation for each token | 2 | 13 | 4×3 | 52 | 10 | 8 | 4459 | elementwise_map |
| 79 | Primality check per element | 2 | 4 | 4×1 | 16 | 10 | 2 | 516 | elementwise_map |
| 24 | First occurrence of each token | 2 | 36 | 4×9 | 144 | 10 | 3 | 32328 | positional |
| 82 | Halve elements in the second half | 4 | 24 | 4×6 | 96 | 10 | 16 | 29016 | positional |
| 71 | Divide each element by sequence length | 2 | 24 | 4×6 | 96 | 10 | 60 | 16008 | numeric_aggregate |
| 31 | Anagram check against 'listen' | 2 | 4 | 4×1 | 16 | 10 | 2 | 516 | elementwise_map |
| 72 | Negate each element | 2 | 4 | 4×1 | 16 | 10 | 20 | 588 | elementwise_map |
| 104 | Exponential of each element | 2 | 4 | 4×1 | 16 | 10 | 11 | 552 | elementwise_map |
| 18 | Frequency class (rare/common/frequent) | 2 | 26 | 4×6 | 104 | 10 | 3 | 16692 | counting |
| 110 | Insert zeros between elements, drop latter half | 2 | 20 | 4×5 | 80 | 10 | 11 | 10440 | positional |
| 69 | Sign of each element (-1, 0, 1) | 2 | 4 | 4×1 | 16 | 10 | 2 | 516 | elementwise_map |
| 87 | Binarize by threshold | 2 | 4 | 4×1 | 16 | 10 | 2 | 516 | elementwise_map |
| 80 | Subtract a constant from each element | 2 | 4 | 4×1 | 16 | 10 | 11 | 552 | elementwise_map |
| 83 | Triple each element | 2 | 4 | 4×1 | 16 | 10 | 11 | 552 | elementwise_map |
| 45 | Double the first half | 3 | 24 | 4×6 | 96 | 10 | 16 | 21984 | positional |
| 114 | Base-10 logarithm of each element | 2 | 4 | 4×1 | 16 | 10 | 10 | 548 | elementwise_map |
| 33 | Odd/even token length | 2 | 4 | 4×1 | 16 | 10 | 2 | 516 | elementwise_map |
| 55 | Hyperbolic sine of each element | 2 | 4 | 4×1 | 16 | 10 | 11 | 552 | elementwise_map |
| 21 | Extract unique tokens | 4 | 50 | 4×12 | 200 | 10 | 3 | 120600 | positional |
| 4 | Fraction of open tokens minus fraction of close tokens | 2 | 20 | 4×5 | 80 | 10 | 1 | 10240 | numeric_aggregate |
| 30 | Tag numeric tokens by range | 2 | 4 | 4×1 | 16 | 10 | 2 | 516 | elementwise_map |
| 90 | Replace a specific token | 2 | 4 | 4×1 | 16 | 10 | 9 | 544 | elementwise_map |
| 39 | Fraction of 'x' up to each position | 2 | 120 | 4×30 | 480 | 60 | 1 | 355440 | numeric_aggregate |
| 130 | Clip elements to [2, 7] | 3 | 4 | 4×1 | 16 | 10 | 6 | 744 | elementwise_map |
| 75 | Double each element | 2 | 4 | 4×1 | 16 | 10 | 11 | 552 | elementwise_map |
| 101 | Perfect-square check | 2 | 4 | 4×1 | 16 | 10 | 2 | 516 | elementwise_map |
| 65 | Cube root of each element | 2 | 4 | 4×1 | 16 | 10 | 11 | 552 | elementwise_map |
| 91 | Set values below a threshold to 0 | 2 | 4 | 4×1 | 16 | 10 | 9 | 544 | elementwise_map |
| 14 | Count of 'a' in the input | 2 | 8 | 4×2 | 32 | 10 | 10 | 1864 | counting |
| 95 | Count distinct prime factors | 2 | 4 | 4×1 | 16 | 10 | 3 | 520 | elementwise_map |
| 84 | Arctangent of each element | 2 | 4 | 4×1 | 16 | 10 | 11 | 552 | elementwise_map |
| 66 | Round to nearest integer | 2 | 4 | 4×1 | 16 | 10 | 6 | 532 | elementwise_map |
| 93 | Swap element n with n+1 when n is odd | 3 | 20 | 4×5 | 80 | 10 | 11 | 15340 | positional |
| ioi | Indirect object identification (GPT-2 shaped, not Tracr) | 6 | 64 | 4×16 | 3072 | 16 | 50257 | — | non_tracr |
| ioi_next_token | IOI trained with next-token loss (not Tracr) | 6 | 64 | 4×16 | 3072 | 16 | 50257 | — | non_tracr |
