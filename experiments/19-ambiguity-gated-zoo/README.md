# Phase 19: ambiguity-gated procedural zoo

Frozen protocol: 60e1ded08e9b442054a5c564cd816617bcfa386a. 16 nominal states, cyclic backbone (all reachable), exact Moore partition refinement, require >=12.5% ambiguous minimal states under seven depth<=2 endpoint outputs, and depth<=5 full signature distinguishes every minimal class. First two eligible seeds per structural rank family; canonical minimized language dedup before training. Train ranks (16,16)/(16,15); test (16,8)/(16,1). No cross-machine output prediction. All 8 machines have 16 minimal states.

|family|draws|eligible seeds|ambiguous counts|ambiguous bucket sizes|
|---|---:|---|---|---|
|perm|4|19002,19004|2,2|2;2|
|map|2|19001,19002|2,2|2;2|
|affine|4|19001,19004|4,4|2+2;2+2|
|reset|4|19003,19004|13,14|2+2+2+3+4;2+2+2+2+3+3|

## Teacher training

24 actual neural networks, 64-unit RNN/GRU and 32-width phase18 causal transformer. 600 update cap, from step201 hard negatives: 256 random histories scored on observable prefix BCE, train on 32 highest-loss plus 32 random. Exact all 256 length8 words, all prefixes, and 256 random length16 histories, at 200/400/600. Qualified RNN/GRU/transformer per family: perm 2/2/0, map 1/2/0, affine 2/2/0, reset 2/2/1 (denominator 2 each). 16/24 qualified. Training including mining 37,862,400 token positions, 2,227,200 sequence forwards; 54 audits 359,424 positions /27,648 sequence forwards. Includes BOS; transformer positions not equal FLOPs. Hard negatives did not fix transformer attrition, no no-curriculum matched control so no causal training claim. Finite audit not universal: extended bank/query histories can fail.

## Within-machine reader and costed bank

128 independent length12 histories each for bank and query, mixed Bernoulli input probabilities .1/.5/.9. Collect all 63 suffix endpoints through length5; only seven depth<=2 hidden endpoints are reader inputs. Source pair training 1,036 balanced pairs from seven qualified models, same short fingerprints, labels equal observed full signature. Fixed ExtraTrees, no target fit. Symmetric relational features: within-future distances/cosines/norms, between-history distances of corresponding endpoints normalized by pooled RMS. No cross-machine output prediction, machine ID or neuron alignment. Source signatures not symbolically filtered (877/896 source bank histories match reference); possible teacher label noise. Source bank acquisition 964,992 positions /56,448 forwards /1,662,080 bytes; separate extra source query audit same cost, not used to train. No cache, replay per suffix; bytes signs 1, hidden float32.

Test 9 models, four independent machine clusters (affine/reset); 1003/1152 query histories and 1017/1152 bank histories valid on full reference future signature. Invalid queries excluded for precision and reported, bank retains invalid signatures rather than privileged symbolic filtering. 547 valid query histories symbolically ambiguous; all have true signature covered in bank, but 162 have no acquired competing signature (bank incomplete), so only 385 genuinely ambiguous covered queries used for candidate matching; 80 affine, 305 reset; candidate counts 2/3/4 =125/69/191. Pair AUC macro .9561, balanced accuracy at default .5 threshold .5267. Ranking much better than threshold classification.

| Unverified direct identification, 385 queries | accuracy |
|---|---:|
| uniform among observed candidates (expected) |34.61%|
| empirical bank-frequency guess (post-primary diagnostic)|67.79%|
| simple nearest native hidden endpoint |92.47%|
| learned relational reader |96.36% (371/385)|

Learned affine 85%, reset 99.34%; nearest affine 85%, reset 94.43%. Per-machine macro learned minus empirical frequency +26.65 pp, four-machine percentile bootstrap [5.38,47.76] pp, exploratory, not confirmation; learned minus nearest +1.29 pp [-8.17,9.15]. Frequency diagnostic added after primary, no changes to learned feature set or policies. Candidate-frequency imbalance important. No established learned advantage over simple native geometry, and unverified guesses are not exact confirmed matches.

## Adaptive behavioral opponent

Both arms independently acquire observed reference bank (128 histories, 63 probes each; 137,856 positions, 8,064 forwards; 8,064 sign bytes vs 237,440 RNN/GRU hidden+sign bytes, 122,752 transformer). Total test banks 1,240,704 positions /72,576 forwards; 72,576 behavioral bytes vs 2,022,272 hidden bytes. Both get same seven short query outputs, hidden also sees seven hidden endpoints. Behavioral policy chooses maximum entropy binary distinction over candidate signatures using suffixes 3..5, shortest suffix tie-break; hidden policy weights by learned pair score. Frequency-weighted behavioral entropy added as diagnostic; identical mean extra cost here. Both stop when one candidate remains. Audit precomputed from actual model executions; policy only accesses selected observable responses and costs are logical replay costs, not physical wall time. Independent full reference audit validates results; candidate-bank matching is not general active automata learning or input synthesis.

| method | exact verified | extra positions | extra forwards | total positions including initial 7 | total logical bytes/query |
|---|---:|---:|---:|---:|---:|
| uniform active behavioral |100%|28.392|1.675|129.392|8.675|
| frequency active behavioral |100%|28.392|1.675|129.392|8.675|
| hidden-weighted active |100%|28.018|1.652|129.018|1640.070|

Hidden extra position saving machine-macro .138 [0,.415], no positive lower interval, query-total weighted saving .29%, much more observation data and source cost. Almost every bucket can be resolved by 1-2 probes; source buckets all size2, unseen reset up to size4. Need pretraining gate on ambiguity AND actual optimal active distinguishing cost, larger candidate sets and rare/delayed observable differences. Compute optimal decision tree cost (or a certified bound) for each bucket using symbolic machine, require baseline headroom, balance train/test by ambiguity and distinguishability cost, forbid symbolically privileged state lists in learner. Next compare full active automata learning (L*/discrimination tree, count equivalence approximation and bank construction) and goal input synthesis with restricted endpoint outputs. No full L* or goal synthesis run here. Transformers require separate architecture/curriculum development on development machines. No accumulation curve or external validation this pilot. Local archive contains all 24 checkpoints, symbolic screen, ledgers and scripts; report only on GitHub.
