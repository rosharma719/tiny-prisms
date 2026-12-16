# Executable causal abstraction: MIPS task replicas and forked futures
2026-12-14. CPU experiment; independent GRUs, not the released MIPS checkpoints or original integer-autoencoder algorithm. Upstream code inspected at [cce9238](https://github.com/ejmichaud/neural-verification/tree/cce9238c6e67603e56bb5f08e678bdcc4f59a7bd). The upstream README distributes weights via Dropbox, inaccessible in this sandbox (DNS/network unavailable). Task generators reimplemented from upstream div_3, div_5, div_7 and alternating_last3 numerical task scripts. No CUDA.

## Question and design
Can internals reduce the evidence cost of constructing a new executable operation? Four finite-state streaming functions, three independently trained 24-wide GRUs per function. These are new functions for each extractor: no operation library, candidate algorithms, number of states or state labels supplied. The extractor knows the binary input/output alphabet and finite-state hypothesis class. No meta-training across families or recipient Qwen experiment. Teachers train on every-step task labels (as upstream), not internal-state supervision. First fixed-length-10 training stopped at >=99.8% exact validation; a partial eight-teacher snapshot shows poor 50-token generalization (0–90%). Mixed training lengths 10,20,40 and a separate length-50 validation condition repair this. All 12 mixed teachers achieve 100% exact at length 20 and >=99.707% exact on 1,024 new length-50 streams; 53.08s total recorded training time. Independent qualification gates were 98% exact at 20 and 95% at 50.

## Learners
- Passive behavior: red-blue merging of a prefix-tree Mealy transducer, requiring observed output consistency. No semantic grammar. Random distinct observed sequences of lengths 6,10,16,20, full output per position; length-50/100 query streams disjoint by length. Count both sequence queries and recurrent token steps.
- Active behavior: L*-style observation table with bounded randomized counterexample queries, cached whole input sequences; all counterexample queries charged. A deliberately simple implementation, not optimal active automata learning. If budget expires before a closed table, count as zero for aggregate accuracy/proof. It can spend many queries on short prefixes.
- Passive/active hidden: same queries as corresponding behavioral method, plus hidden trajectories. KMeans 1–24 states, train/validation split across observed sequences, transition/output majority and self-loop fallback; choose smallest k within .005 token accuracy of best validation. No true state labels used. Clusters can be excessively fine, and transitions fail to generalize.
- Future hidden: linear ridge readouts from hidden states to final output for each observed suffix of lengths 1–3; embed each state in the predicted-future coordinate system (no extra queries). KMeans 1–16 with validation for depth/k; transition table as above. Corresponding within-trajectory shuffled-state arm retains behavior but destroys aligned hidden correspondence. This is a continuous-to-discrete, MIPS-inspired ablation, not the authors' autoencoder.
- Multistart behavior: 16 input-order permutations of the same observed trajectories, choose smallest output-consistent transducer, no new teacher queries or test labels. Added after observing instability of greedy merging. Stronger behavioral control; not matched optimizer wall-time, report query/step costs separately.

Independent measures: functional exact teacher and gold agreement on 512 sequences each at length 10/50/100; representational state recovery via majority mapping fitted on independent evaluation calibration, plus ARI; causal natural full-state interchange at 12-token prefix boundary on 512 donor/recipient pairs and common 12-token suffix, score exact edited output on active cases and changed/unchanged tokens. True abstract states are used only for evaluation. Natural full hidden state swap in a deterministic GRU is equivalent to donor-prefix replay; this is an interface sanity test, NOT identification of a unique internal mechanism, partial subspace causal fidelity or cross-model causally aligned edits. Gold finite-state equivalence is proven by exhaustive reachable product-machine traversal; report shortest encountered witness on failure. This proof is about the extracted program vs the known task algorithm, not a global proof of teacher correctness. No proof/reference used for selection. Each teacher's generated machine executes independently of the teacher. Compose distinct tasks in all ordered pairs with no refit; score 512 streams length 100 against gold composition and native teacher composition.

## Main panel (12 teachers, support panel 902)
Mean exact sequence accuracy on length 50 (%):

| Arm | 8 queries | 16 | 32 | 64 | 128 |
|---|---:|---:|---:|---:|---:|
| Passive behavior | 75.05 | 100 | 100 | 100 | 100 |
| Active behavior | 0 | 25.24 | 25.24 | 25.24 | 100 |
| Passive hidden | 34.94 | 34.80 | 48.13 | 43.68 | 47.75 |
| Active hidden | 0.08 | 9.44 | 29.57 | 37.83 | 51.09 |
| Future hidden | 58.38 | — | 76.74 | — | 92.33 |
| Future shuffled | 0 | — | 0 | — | 0 |

At 128 queries, future hidden: 11/12 exact equivalence proofs, 97.35% state probe, 94.85% active edit exact; raw passive hidden: 5/12 proofs, 69.75% probe, 54.22% active edit exact. Passive behavior reaches 12/12 proofs, 100% state probe and 100% active edit exact at 16 queries (194 recurrent steps). Future hidden and passive behavior both use exactly the same evidence at 8/32/128 queries (100/382/1690 recurrent steps). Proof counts at 8: passive 9/12, future 7/12, raw hidden 3/12. Active behavior reaches 12/12 at 128-query cap, actually 990 steps on average; not an optimized active baseline. The teacher outputs occasionally deviate from gold for longer inputs; report both separately. Gold exact and proof scores here are not claims about neural teacher exactness.

## Low-budget replication (two extra support panels 903/904, 24 episodes per budget)
Mean length-50 gold exact (%); proofs out of 24 in parentheses:

| Arm | 2 | 4 | 8 | 16 |
|---|---:|---:|---:|---:|
| Greedy behavior | 13.13 (3) | 32.96 (6) | 64.50 (15) | 64.16 (15) |
| Future hidden | 0 (0) | 29.17 (7) | 47.15 (11) | 75.08 (18) |
| Multistart behavior | 27.66 (6) | 64.99 (15) | 92.50 (22) | 100 (24) |

The apparent future-hidden benefit over greedy behavior at 16 disappears with multistart. At 16, multistart also reaches 100% state probe and active edit exact, vs future hidden 84.08% and 76.25%. Mean teacher steps 26/45/101/193 across these budgets, matched across arms. Selection cost differs, so no wall-clock acquisition-speed claim. No statistical independence of all episodes: same teachers and support panels shared between tasks; treat as exploratory robustness, not a confidence interval.

## Independent composition
At 32 queries, 36 ordered task pairs across three seeds, 100-token streams: passive behavior 100% gold exact (98.9% teacher composition), passive hidden 18.7%, future hidden 50.6%. At 128: 100%, 17.8%, 84.1%. No operation sees paired programs during acquisition. Composing verified machines guarantees the composed gold operation by construction. This is actual executable acquisition but still finite-state, not educational transfer into another neural model.

## Decision
The state representation based on possible future continuations is much stronger than raw activation clustering, and shuffled states fail. But strong behavioral program induction is better, even without a fixed library of candidates. Do not scale this finite-state benchmark. Next genuinely discriminating test needs nontrivial hidden structure (multiple objects, partial interventions, held-out intervention families and verified mediation) and a setting where full observable trajectories do not already identify a compact automaton. Use identical behavioral queries plus internals, include a strong search baseline; distinguish novel functional acquisition from learning the teacher's particular causal mechanism. Try qualified InterpBench or CLRS, or MIPS continuous/register tasks such as covariance and line fitting, with symbolic regression and causal abstraction. No GPU spending justified by these results alone. The representation lesson is to use predictive-future state equivalence instead of raw neuron geometry; causal/functional fidelity must be checked separately.

## Reproduction
Python + torch + numpy + scikit-learn. Set OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1. From this directory:
```
python teachers.py --mixed --steps 4000
python extract.py --tasks div3 div5
mv extraction.json extraction_first.json
python extract.py --tasks div7 alternating3
python future.py
python low_budget.py
python search_control.py
python verify.py
```
All raw per-episode data, extracted machines and equivalence certificates are in the reproduction archive. `extraction_first.json` includes an additional earlier partial div7 run; verifier explicitly filters that file to div3/div5. Teacher checkpoints can be regenerated with the training script and were omitted to keep archive small. The partial fixed-length log is preserved as diagnostic evidence. Exact library state transitions are included in JSON; scripts are not original upstream code. No pretrained Qwen or released MIPS checkpoint was tested. No remote job launched.
