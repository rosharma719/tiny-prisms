# Phase 20 — exact behavioral cost gate and cross-network reading

Protocol frozen at 9560c06d9037dfb243c340d9029310bc916da30b. Twelve 16-state minimal reachable Moore machines, first three draws per structural rank family all pass. Fixed 176-word panel (all <=4, constant runs to16, seeded random longer words), 1665 total suffix steps. Gate enumerates all reachable output masks by inverse-image BFS, then computes optimal uniform expected endpoint-query transition cost over candidate subsets. This is exact for independent reset-to-snapshot endpoint queries, not all black-box APIs. No symbolic labels/transitions supplied to reader or bank.

| family | gated bucket sizes | exact optimal uniform expected cost |
|---|---|---|
| perm (train) | 12,12,9 |22.167,22.583,16.222|
| map (train) |7,5,6|10.571,8.600,10.833|
| affine (test)|6,8,7|8.667,11.250,8.857|
| reset (test)|10,13,10|22.200,47.846,22.200|

Original 24 teacher training: 14 qualify (perm RNN/GRU 0/1, map 1/1, affine 3/3, reset 2/3, out of three each). No complete source pair, so frozen source qualification failed. Exploratory repair of all nine rejected source models (1200 extra updates max, 32-token histories, lr .001, fresh audit) qualified four more: perm GRU20001, map RNN20002, GRU20001/20003. Two complete hard-source pairs (map20001/20002). No repair of held-out teachers. Total 18/24 qualified, 5 held-out machine pairs. Original training 126080000 positions/5043200 forwards, repair 88704000/2688000, backward extra. Original 72 audits, repair 21, each 8704 positions/512 forwards. Original and repair gates are exact on finite length8 exhaustive and length24 sampled histories; repaired audit seed differs. Additional legacy control adds three earlier phase19 source pairs (map19002, perm19002/19004), explicitly easier machines, not original plan. No target fit. Transformer training excluded.

## Cross-network read

Independent histories, independently trained RNN/GRU on the same generated machine, both transfer directions; within-trajectory distance/cosine/norm features only, no cross-coordinate distances or paired histories. Pair labels from observed 176-output signature equality conditional on matching short output pattern. Train ExtraTrees fixed parameters. Query gate determined symbolically for scoring only. 872 hard queries; 790 correct native full signatures, 789 also covered by competing acquired bank signatures, all 789 evaluated. Report conditional accuracy; unconditional ceiling at full budget 789/872 (90.48%). Bank includes invalid native signatures rather than privileged filtering. Raw cross-network NN 11.91%, uniform tie-order guess 24.21% (not randomized uniform expectation), frequency 30.42%, nearest relational descriptor 52.60%, learned hard-source 21.55%, mixed 21.80%. Affine/reset nearest descriptor 56.20/40.76%; learned 19.67/27.72%. No learned geometry advantage.

## Accuracy versus additional suffix-step cap

Both arms have same snapshot API, 35 initial prefix/short steps, 7 calls, 7 bytes behavioral or 1799 bytes internal. Query audit is offline and costs all probes; only selected responses visible to simulated policy. Behavioral opponent finite-budget DP optimizes expected MAP accuracy with empirical frequency or uniform priors using acquired panel, greedy fallback when >14 candidates due to invalid neural signatures (35/789 cases). Learned/relational arms use weighted entropy per step and MAP, not same DP; matched greedy controls run separately after primary. Initial attempted sweep was stopped before full results to cache behavioral DP and use cost-aware greedy for internal policies; no target training or feature tuning. This is an exploratory repair-dependent pilot, not confirmation. Report guesses separately from uniquely distinguished candidates.

|cap|frequency DP accuracy|hard learned|uniform DP|greedy relational (post-primary)|
|---:|---:|---:|---:|---:|
|0|30.42|21.55|24.21|52.60|
|4|46.13|35.11|37.77|70.60|
|8|66.67|61.85|58.94|84.16|
|16|92.90|91.63|89.86|96.45|
|32|98.23|99.49|99.49|100|
|64|100|100|100|100|

At cap64, mean additional steps/forwards frequency DP 14.027/3.801, hard learned 12.594/3.285, matched greedy frequency 12.535/3.169, greedy relational 10.968/2.800. All uniquely resolved and correct at cap64. At cap8, uniquely identified and correct: frequency DP 44.23%, learned 24.08%, greedy relational 36.88%; at cap16 81.88%,83.02%,84.03%. Relational accuracy gains at tight budgets include unverified guesses. Matched greedy frequency accuracies [30.42,42.33,66.67,92.52,97.97,100]; greedy uniform [24.21,36.76,53.99,89.86,99.49,100]. Machine macro greedy relational minus frequency DP at 8 = +18.80 pp, 5-machine descriptive percentile bootstrap 95% [4.40,35.24], posthoc diagnostic only, no multiple-comparison adjustment. At 4 +24.64 [14.35,35.19]; at 16 +5.70 [-4.77,21.88]. At full identification, greedy relational saves 2.02 steps machine macro over matched greedy frequency [0.52,4.42]; pooled 1.57 steps. Learned saving versus DP is not a matched-policy advantage (greedy frequency slightly cheaper). No total cost advantage.

Acquisition per reference model 256 histories, 432640 transitions /45056 forwards /45056 sign bytes or 503808 with hidden. Source training acquisition per machine pair 865280 transitions/90112 forwards/1007616 hidden+sign bytes. Hard two pairs 1730560 steps, mixed five 4326400 steps; source fit time and cache memory not charged as transitions. Test full audits same per-model collection, shared between directions in offline implementation; no physical wall-time claim. At cap64 total query steps incl initial 35: frequency DP49.027, learned47.594, greedy frequency47.535, relational45.968. Logical bytes greedy frequency10.169, relational1801.800. Bank and training cost separate; no joint win.

## Accumulation

Nested hard-source 1/2 machines, 4096/8192 balanced training pairs: direct hard query accuracy 22.18/21.55%. Mixed legacy+hard source order map19002, perm19002, perm19004, map20001, map20002; nested 1/3/5 accuracy 14.07/21.17/21.80%. No reliable hard-only accumulation, mixed curve small and below frequency and relational controls. Full fixed-budget curves measured for final source bank only, not every accumulation point. No external benchmark, no new Transformer training. Next: repair hard source diversity before scale; objective should learn relative rankings against the relational nearest baseline rather than balanced pair classification; investigate independent feature scaling/invariant local transition geometry and train budgeted value directly. Transformer work separately compare causal depth, positional strategy, long-history curriculum and sufficient state (KV cache vs last token), qualify on held-out future domains.

Local archive cost-gated-cross-network-study.tar.gz contains original+repair checkpoints, six legacy source checkpoints, all scripts and results including per-query ledgers and qualification CSV. GitHub contains protocol and report only.