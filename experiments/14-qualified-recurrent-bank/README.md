# 14 · Qualified recurrent teacher bank and learned predictive-state read/write

2026-12-17, PyTorch CPU. 40 newly trained 64-unit RNN/GRU models, terminal BCE only, 600/1200/1800 updates, mixed positives/one- and two-bit errors/random negatives. No intermediate progress supervision. Exhaustive qualification on each 4096-input domain, zero false positives/negatives required.

| Task | RNN | GRU |
|---|---:|---:|
| 12-bit secret | 7/8 | 8/16 |
| 6-bit secret with 4-symbol alphabet (high bit irrelevant) | 8/8 | 8/8 |

H12 qualified RNN seeds 102–108; seed 101 failed with 7 false positives. GRU qualified 102,103,104,111,112,113,115,116; rejected 101,105,106,107,108,109,110,114 with 2,8,12,1,4,2,19,1 false positives respectively. No false negatives. H6 all seeds 201–208 for both architectures qualify. 58,060,800 training recurrent forward steps, 5,452,800 sequence forwards, 42,600 optimizer batches (backward cost additional). Qualification across checkpoints 3,096,576 recurrent steps, 290,816 sequence forwards, 1,163,264 terminal float32 bytes.

## Learned reader, held-out teachers

Two-fold crossfit grouped by actual secret; 9/6 and 6/9 source/test teachers. All 15 H12 teachers held out once. Self-supervised target derived from exhaustive source terminal outputs: whether any successful suffix exists. No secret or semantic progress labels supplied to reader. Use all positive prefixes and up to 64 sampled negatives per depth. Two-step future endpoint features: logit mean/std/min/max and depth for both arms; hidden arm adds permutation-symmetric dispersion/norm/distance summaries over 64 units. Class-balanced histogram gradient boosting, no target fitting. Mean held-out diagnostic AUC hidden+logit .7763 vs .6718 logit alone. Audit uses sampled negatives and exhaustive future outputs, separate from search costs.

| Recurrent step cap | Learned hidden+logit | Learned logit | Hidden dispersion heuristic | Terminal logit hill (32 trials/teacher) | Hidden sequences / bytes | Logit sequences / bytes |
|---:|---:|---:|---:|---:|---:|---:|
|672|1/15|1/15|0/15|8.125%|86 / 18776|86 / 344|
|2552|2/15|0/15|2/15|40.208%|304 / 64704|304 / 1216|
|9080|6/15|1/15|5/15|64.792%|984 / 198496|984 / 3936|

Hill actual mean steps/sequence forwards/bytes: 655.22/54.60/218.41; 2023.50/168.625/674.50; 4900.85/408.40/1633.62. Learned searches deterministic, replay prefixes (no caching); 12 batch invocations each. Logical observation bytes, not hardware traffic. Source acquisition per fold costs 544752 or 363168 steps, 48420 or 32280 sequences, 3152016 or 2101344 hidden+logit bytes, 193680 or 129120 logit bytes. Fits under .11 CPU seconds each, teacher training separate. At largest cap hidden learned solves 2/8 GRUs and 4/7 RNNs. No cost advantage, even excluding pretraining. Improved state recognition does not ensure successful search. Need target-side cached execution, calibrated uncertainty and strong hybrid baseline.

## Read/write with state coverage

H6, alphabet of four learned input symbols, only low bit matters. Each semantic prefix has multiple distinct histories. Eight independently trained matched-secret RNN/GRU pairs, both directions. Depths 2–5, split by first symbol nuisance bit, no semantic state labels used in predictive fit. Binary vector of outputs across every remaining suffix defines predictive state; learn source hidden->signature with balanced logistic regression, write stored native recipient state with matching predicted signature, actually run recipient from that state against every suffix. Raw ridge (paired histories) and geometric nearest-native controls also tested. 10,880 held-out histories across directions/depths, 480 live, 10,400 dead. Both signature classes covered in every bank. Read, raw write, geometric snap and predictive snap each pass all 10,880, including all 480 live. Coverage repaired; no evidence snap improves precision here. Related histories share relevant prefix, both recipient and source already know task. Bank+prefix cost 1,776,640 steps / 305,664 sequence forwards / 12,189,696 bytes; held-out future audit and three write rollouts 2,555,904 steps / 655,360 forwards / 2,621,440 bytes. Bank cost includes both models' held-out hidden prefix extraction; totals no reuse across directions. Decoder fit and storage separate; eight native representatives per recipient across depths, each 256 bytes, signatures additional. Qualification covers natural histories not arbitrary state edits.

## Limits and next gates

Next: many distinct nonterminal predictive states, independently trained source/recipient and held-out secret decoders, repeated read/write cycles, matched cache-aware steps/forward passes/bytes, amortized source acquisition. Do not conflate decoder correctness with learning a new computation. Complete runnable code, all qualification rows, raw ledgers and 31 trained checkpoints generated in conversation archive qualified-rnn-bank.tar.gz; this GitHub commit contains aggregate report only, not the archive or checkpoint bytes.
