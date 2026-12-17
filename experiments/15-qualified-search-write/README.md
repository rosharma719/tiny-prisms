# 15 · Qualified H16 search and multi-state writes (2026-12-17)

CPU PyTorch. This is an exploratory extension of 14, not a preregistered confirmation. Full local bundle contains code, checkpoints, raw ledgers. Census assets were not available in this runtime (network DNS unavailable), so no CLRS retraining was performed.

## H16 bank

Terminal-only BCE; 64-unit tanh RNN/GRU. Original procedure seeds 301–308, 3/8 RNN and 0/8 GRU qualify. Hard-negative mining seeds 321–325 RNN and 321–328 GRU, sample 256 random near misses (1–5 bits), choose 64 high-logit negatives plus random negatives/positives. 4/5 RNN, 7/8 GRU qualify. Total 7/13 RNN, 7/16 GRU. Exact enumeration of all 65536 strings at each training checkpoint. 188006400 training recurrent forward steps, 11750400 sequence forwards including mining; backward cost extra. 63 qualification runs, 66060288 steps, 4128768 forwards, 16515072 observation bytes.

## Search (H12 source, H16 target)

Same 15 qualified H12 teachers as phase 14, readers trained on source future success derived from exhaustive terminal output. 907920 steps, 80700 source forwards per arm, hidden 5253360 bytes vs logits 322800. No H16 fitting. Diagnostic AUC on sampled H16 prefixes: hidden .8650 vs logits .7274 (RNN .8052/.6998; GRU .9247/.7550). Evaluation target uses known secret only for diagnostic, not search. Best-first queue retains alternatives, priority log(reader probability)+.12*depth, batch up to 8 parents, 2-step lookahead. Cached continuation API shared by all cached arms, hidden snapshots kept server-side for black-box arms. Logical output bytes include all prefix logits even if hill ignores them; physical cache memory and transport not counted. Each cache miss one recurrent transition/forward, replay hill full H16 per sequence. All arms stop at a positive terminal logit. Hidden endpoint reads charged 256 bytes each, logits 4. Success across 14 teachers (deterministic best-first; 8 random hill trials per teacher):

| cap | method | success | actual steps | forwards | bytes |
|---:|---|---:|---:|---:|---:|
|2048|hidden best|6/14|1727.1|1727.1|395882|
|2048|logit best|1/14|1993|1993|7972|
|2048|cached hill|16.07%|1874.3|1874.3|7497|
|2048|replay hill|8.04%|2003.3|125.2|501|
|8192|hidden best|10/14|3760.9|3760.9|751007|
|8192|logit best|6/14|6659.7|6659.7|26639|
|8192|cached hill|56.25%|5678.4|5678.4|22714|
|8192|replay hill|18.75%|7354.1|459.6|1839|

At 8192, hidden best RNN 4/7 vs cached hill 58.93%, GRU 6/7 vs 53.57%. Positive transition-budget signal driven particularly by GRUs; not a joint cost or statistical superiority claim. Hybrid using behavioral best-first and spending hidden-byte allowance (32/128 KiB) on scores closest to .5: 2048 success 1/14 and 0/14; 8192 success 5/14 and 6/14. Neither beats pure behavioral search reliably. Class-balanced classifier scores not calibrated posterior uncertainties. Next: cost-aware value of information, adaptive backtracking and compact server-side feature observations with compute accounted, held-out policies.

## Eight predictive states

Task: parity of last three low bits; four learned symbols (high bit irrelevant). Five RNN and five GRU models trained on terminal BCE at lengths 1–8, all qualify exhaustively at lengths 1–6. 3736832 training recurrent steps and 832000 forwards. Distinct 8 predictive states (observable signature for empty suffix and all 1–3 step suffixes; 85 bits). Source and recipient paired histories, bank from 288 distinct short histories per direction (lengths 3–5), longer length-6 histories held out. Each native bank representative checked against symbolic reference via complete future signature. All eight classes covered. Reader logistic regression on signatures derived from observed futures, raw ridge on paired activations, geometric snap to observed recipient vector, predictive snap to validated representative. Earlier length-3-only fit was weaker; report expanded bank separately. Stronger audit on 2560 held-out histories, 2548 qualify in both source and target under entire future signature, 12 fail native checks and excluded from precision denominator but reported. 100% bank coverage. Noise is iid per-coordinate Gaussian on source hidden vector; desired signature is clean reference.

| noise | reader | raw write | geometric snap | predictive snap |
|---:|---:|---:|---:|---:|
|0|100%|85.20%|98.67%|100%|
|.05|100%|69.74%|96.66%|100%|
|.15|100%|44.51%|78.34%|100%|
|.30|99.76%|25.31%|54.91%|99.76%|

16 alternating cross-architecture transfers interleaved with one native action, score complete future signature against symbolic reference after every step, 640 trajectories (64 x 10 directions). Noisy single write results separate from unperturbed repeated writes. All-step exact: raw 16.56%, geometric 86.72%, predictive 100%. Last-step exact raw 59.69%, geometric 98.28%, predictive 100%; native endpoints both 98.44% at step16. Native length>6 is not universally qualified; symbolic reference is essential. Same computation, paired histories, fixed bank, not new mechanism transfer or general decoder. Aggregate bank and bidirectional fit evidence 2676480 steps, 979200 forwards, 6865920 logical bytes; write audit 8202240 steps, 3015680 forwards, 13496320 bytes; cycle audit incl two native baselines 11732480 steps, 4353280 forwards, 30842880 bytes. These count every evaluated signature (84 nonempty suffix forwards, 228 recurrent steps, 85 output scalars) and hidden observation reads, no claim of physical traffic. Fits/caches and model training separate. Eight 64-float representatives = 2048 bytes per model, signature/readers additional.

## Census and CLRS

Screen saved ground-truth audit of all 36 graph teachers using exact==1 on each of last 3 loops, fixed horizons 8/16. 16-node 20/23, 32-node 17/16, 64-node 5/9, nine pass all sizes at horizon16. Not a new independent qualification run. See census-screen.json. Added atlas/codec/teacher_gate.py for fresh independent graph audit with fixed horizons and per-case ground truth, not run here because native assets absent. Do not treat teacher agreement as task correctness; don't pick best loop on held-out graphs. Requalify full edited continuations using appropriate reference when semantics are defined, train/repair rejected teachers with larger graphs and horizon curriculum, preserve exact native oracle baselines. External insertion-sort, Bellman-Ford and BFS panels require ground-truth evaluation separate from teacher reconstruction fidelity; actual repair/retraining pending.
