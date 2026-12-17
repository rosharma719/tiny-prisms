# Phase 23 — what is adaptation worth?

Protocol frozen at 31ab7670fca4961682e8c0ab1c615196fb2fc4c0. All six phase22 source machine pairs and six phase21 target machine pairs, both transfer directions. No new teacher training, target machines reused; fresh independent histories. Reference bank from other architecture, support and evaluation histories independently sampled; exact duplicate evaluation strings and all strings appearing anywhere in support stream removed. 2404 unique evaluation histories, 1684 symbolically gated, 1676 valid covered competing-candidate queries. Three nested random support permutations per direction; repeated support permutations are not independent machine observations. No target hyperparameter tuning. CPU, native outputs precomputed, logical selected query costs not physical runtime.

## Methods and acquisition

49 frozen descriptor, 147 derived features (log1p squared difference, absolute difference, mean); center per candidate bucket, divide by per-bucket feature std floored .05, clip ±3 and scale 1/sqrt(147). Fixed base score -log(mean squared descriptor distance+1e-6). Generic residual ridge target 4*(onehot - base softmax), lambda1, clip correction ±2. Pooled warm start is ridge coefficient fit on all six source pairs; target update regularized toward this prior. Meta uses diagonal scale for ridge features, learns from 100 source episodes, support 4/8/16 and 16 disjoint episode query indices, Adam .03, regularize .05 mean(log-scale²), bound log-scale ±log4. All target fits use same ridge solve and same acquired support. Zero support meta and generic exactly preserve frozen descriptor. Source counts 1/3/6 nested seed then family order (map20001,perm20001,map20002,perm20002,map20003,perm20003).

Support: sample independently from actual target history stream; only inspect observed depth2 bucket ambiguity, not symbolic eligibility/validity. Skip duplicate input strings without querying them. Frequency-weighted greedy entropy per step until singleton or 64 extra steps; label with surviving observed bank signature; failed acquisitions and unambiguous histories still charged initial short observations. No true signature exposed to fit except selected behavioral responses. 36 streams, all reach32 labels, 1152 acquired labels, seven fail independent full native/signature audit; not filtered in fitting. This is bank-conditional certification, not global equivalence. Costs per direction:

|labels|steps|forwards|logical bytes|
|---:|---:|---:|---:|
|0|0|0|0|
|1|77.61|15.33|3201.11|
|2|141.61|27.89|5702.56|
|4|273.47|54.08|11154.53|
|8|525.47|104.08|21209.86|
|16|1088.92|216.00|44070.22|
|32|2163.50|429.39|86992.94|

Each target bank 432640 cached recurrent positions /45056 forwards /503808 logical bytes. Source bank and independent episode query collections: 10,381,312 steps /1,081,344 forwards /10,256,384 logical bytes for six pairs, 1,730,560/180224/2015232 for first pair, 5,191,168/540672/5,587,? bytes for first three (exact sum 5,586,944). Source teacher qualification/training separately sunk and not included. Source episode labels from observed full signatures, exlist filters symbolic validity/eligibility for source tasks as in phase22 (privileged source sampling, not target fitting); source histories independently sampled but not exact-string deduplicated. Full target collection: 36 collections (bank/support/eval for 12 networks), 15,575,040 positions/1,622,016 forwards, including 10,383,360 positions /1,081,344 forwards for offline full support/eval audits, not charged as necessary online cost. Audit cost separate, logical inference bytes, no physical FLOP equivalence. All methods share bank/evidence.

## Results

Machine-macro equal direction then machine weights, average support replicas. Percentages. MAP estimates may be unverified.

|target labels|generic top1|warm top1|meta1 top1|meta3 top1|meta6 top1|generic cap8|meta1 cap8|meta3 cap8|meta6 cap8|
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|0|59.84|51.83|59.84|59.84|59.84|77.28|77.28|77.28|77.28|
|1|57.79|54.60|54.94|53.94|53.69|77.04|79.12|77.27|78.27|
|2|59.97|58.72|58.51|58.00|57.64|81.18|81.24|79.84|80.10|
|4|65.40|63.98|68.81|69.83|68.37|85.30|84.31|84.20|84.64|
|8|70.34|68.01|73.63|74.18|73.36|86.52|86.66|87.23|86.49|
|16|75.00|72.74|76.80|77.74|77.73|87.36|87.30|88.18|88.12|
|32|79.98|78.54|81.64|81.66|81.54|89.45|90.21|90.36|90.67|

All caps 0/4/8/16/32/64 and all counts completed. Generic cap8 gain vs frozen at 4/8/16/32 labels = +8.02 [1.61,15.55], +9.24 [3.67,17.14], +10.09 [4.66,17.39], +12.17 [6.94,18.89] pp. Generic32 direct gain +20.13 [12.75,27.94]. Meta6 vs generic at 4/8/16/32 cap8: -.66 [-2.03,.60], -.03 [-1.64,2.06], +.76 [-.61,2.54], +1.23 [.05,2.56]. Meta6 vs generic direct at4 +2.97 [1.15,5.01], at8 +3.02 [1.09,4.89], at32 +1.56 [-.38,3.86]. Descriptive 20k machine-cluster bootstrap over six reused machines, not multiplicity-adjusted or fresh confirmation. Source accumulation not monotone in direct or 8-step accuracy; meta6 narrowly positive at cap8/32 labels, no economic demonstration. Warm-start generally worse than target-only. Support labels not distinct semantic states. One label can hurt.

|cap|frozen MAP|generic4 MAP|generic32 MAP|meta6/32 MAP|frozen verified|generic4 verified|generic32 verified|meta6/32 verified|
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|0|59.84|65.40|79.98|81.54|0|0|0|0|
|4|68.05|76.13|84.85|86.50|9.20|see raw|see raw|see raw|
|8|77.28|85.30|89.45|90.67|35.54|41.24|48.57|50.16|
|16|84.88|91.97|92.17|93.42|67.94|81.65|85.17|87.40|
|32|94.00|94.97|96.12|96.14|90.87|92.27|93.61|94.22|
|64|99.44|99.51|99.68|99.70|99.04|99.25|99.43|99.38|

## Pricing

At >=90% MAP, cheapest tested frozen cap32 94.00%, 48.0902 actual total query steps; generic4 cap16 91.97%,44.7310; generic8 cap16 91.11%,44.3943; generic32 cap16 92.17%,44.0913. Generic4 evidence 273.47 steps, saving3.3591/query, break-even ~82 subsequent queries/direction (common bank cancels); generic8 ~143, generic32 ~542. At >=90% unique+correct, frozen cap32 90.87%/48.0902; generic4 cap32 92.27%/46.8218, break-even ~216. At >=99% unique+correct, frozen cap64 99.04%/49.922, generic4 cap64 99.25%/48.408, break-even ~181. These are discrete tested threshold comparisons, not exactly matched realized accuracy. Target-only adaptation pays off in transitions if sufficient queries, no logical-byte break-even on realistic volumes: ~11.15 KB support for four labels, query bytes 1801 vs 1802; observations remain larger than behavioral-only baseline from previous phases. At M=10 target directions, Q=1000 queries/direction, >=90% MAP cheapest generic among tested points 8 labels, 477.56 amortized steps, 2326 bytes/query; frozen 480.73 steps,2305.49 bytes; meta6/32 at cap8 1513.92 steps,3417 bytes. Six-source meta cost dominates. Against generic32 at >=90% MAP, meta6/32 cap8 uses40.9822 rather than44.0913 query steps, saves3.1091; source evidence alone break-even ~3.34M total queries across target directions, and generic's realized accuracy is higher. Meta1/32 cap8 90.21%/40.9341 with ~1.73M source steps, ~548k total queries vs generic32. Posthoc threshold comparisons, not robust advantage. Full pricing grid covers M1/10/100, Q100/1000/10000, MAP and unique-correct thresholds, query/support/bank/source steps, forwards, logical bytes. No dollar or hardware-specific byte/step conversion; backward and fitting cost additional.

Conclusion: low-shot target adaptation genuinely improves cross-network identification; source-pretraining has modest direct ranking benefits but weak/nonmonotone accumulation and unproven economics. Reuse only as exploratory test, need fresh machines and cost-aware active selection of diverse correspondences. No new Transformer or external check.

Local adaptation-curve-study.tar.gz contains runnable scripts, prior checkpoint dependencies, all raw per-direction/per-rep curves, support ledgers, bootstrap summaries and price grids. GitHub report/protocol only.