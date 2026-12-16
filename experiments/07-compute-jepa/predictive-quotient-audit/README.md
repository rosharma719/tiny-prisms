# Predictive quotient and causal-interface falsification audit

**2026-12-14 (US Eastern). Exploratory CPU audit, not a new capability acquisition result.** Input artifacts are the three trained shared 64-wide GRUs and rank-8 interchange operators from the preceding `factorized-fidelity` experiment, Git commit `ab9b23dd4dc0947998231307fb981ecb7897a448`. These networks perform simultaneous binary long division by 3 and 5. The abstract computation has two independent remainder registers, three and five possible values; the native network is a single recurrent state. Previous extraction experiments supplied the input/output partition. This audit investigates why predictive embeddings do not give executable abstractions and whether successful learned interventions actually obey variable semantics. No original MIPS checkpoints, CLRS, Qwen, CUDA or new teacher training were used.

## 1. Hypotheses and literature

* H1: the predictive target fails to identify the computational state. Test direct teacher responses under continuations of increasing length. Related: [Predictive Representations of State](https://papers.nips.cc/paper_files/paper/2001/hash/1e4d36177d71bbb3558e43af9577d70e-Abstract.html), [Learning Invariant Representations for Reinforcement Learning without Reconstruction](https://ai.meta.com/research/publications/learning-invariant-representations-for-reinforcement-learning-without-reconstruction/).
* H2: accurate future calibration labels and discretization suffice to repair the current hidden-extraction pipeline. Compare true future signatures, hard thresholding passive future regressions, supervised signature classification, and same-query behavioral program synthesis. Separate data insufficiency, readout capacity, and initial-state anchoring.
* H3: behavioral learning cannot recover the factorization without supplied variable identities. Test an input-channel dependence screen and an active observation-table learner inspired by [Weiss et al., Extracting Automata from Recurrent Neural Networks Using Queries and Counterexamples](https://proceedings.mlr.press/v80/weiss18a.html). This is a small Mealy adaptation, not reproduction of their RNN abstraction procedure or exact equivalence oracle.
* H4: a highly accurate native interchange operator implements an abstract variable assignment robustly. Test prefix-length shift, repeated assignment, overwrites, same-value substitutions, commutativity, and exhaustive finite continuations. Related: [Distributed Alignment Search](https://proceedings.mlr.press/v236/geiger24a.html), [Causal Abstraction](https://www.jmlr.org/papers/v26/23-0058.html). Our learned orthogonal copy is a DAS-like restricted operator with native counterfactual-state loss, not a novel causal alignment method by itself.
* H5: increasing edit rank is sufficient to remove the remaining violations. Refit rank 16 with the same 128 triplets and 500 AdamW updates and compare on the same exhaustive panel. Parameter count changes; this is a rank diagnostic, not a matched-compute architecture comparison.

## 2. Predictive state partitions and sparse calibration

`partition_repair.py` uses K=4/8/16 length-12 passive sequences, one randomly selected teacher-output bit per timestep (the previous sparse evidence contract), three shared support panels per each of three independently trained teachers. An extra K=32 panel series was completed only for seed 0; do not pool it as a balanced run. All panels use new seeds relative to the prior study. Actual signatures are the first 1–4 bits from each output head when continuing each hidden prefix with zero input on both channels. The computation of these signatures can equivalently use black-box prefix replay. Reference states/algorithms used only for evaluation. The zero suffix is a manually selected informative experiment, not a learned optimal continuation.

At 128 held-out length-12 prefixes (1,664 time states including duplicate empty prefixes) per teacher, depth 1 yields 2/2 signature classes, depth 2 yields 3/4, depth 3 yields 3/5 for every teacher with ARI 1.000 for div3 and 0.99893–1.000 for div5. At depth 4 one teacher shows a spurious sixth div5 class due to a rare native error. This is direct evidence that a short behavioral future distinguishes the intended states, not proof of global teacher equivalence.

For each passive panel, choose B distinct input prefixes from the panel, query three zero symbols and both output heads (6 bits per fork). The behavioral arm incorporates these labels in the prefix tree, plus the original sparse observations, searches eight merge orders and chooses the smallest consistent machine. Variable-length prefixes are padded with zero input and unobserved labels for the existing rectangular search implementation; this can influence search. The hidden arm fits multinomial logistic classifiers of the actual signature on the corresponding 64-d native states, anchors the directly labeled prefix states, predicts signatures on remaining passive states, then estimates majority-vote transition/output tables using the original sparse outputs. It uses the new suffix bits as state labels, not additionally as explicit transition observations. Both are told the input/output partition. This compares two pipelines with the same observed fork evidence, **not** all optimal algorithms that use internals. A shuffled signature-label control and passive hard-quantization/soft-clustering arms are included. No correct state count given except the named `passive_soft_oracle_k` arm. `all_actual_forks` is an upper bound with one fork per observed prefix state (including repeats); it still uses sparse original outputs for transition output labels.

| K passive | B extra forks | Behavior certified / 9 | Hidden certified / 9 |
|---:|---:|---:|---:|
|4|0|0|0 (both passive hard and oracle-count soft)|
|4|4|1|0|
|4|8|1|0|
|4|16|9|0|
|4|32|9|3|
|8|0|7|0|
|8|16|9|0|
|8|32|9|0|
|16|0|9|0|
|16|32|9|0|

All actual forks: 6/9 certificates at K4; 9/9 at K8 and K16. Imperfect K4 coverage is a separate bottleneck. Neither thresholding passive future readouts nor supplying correct count to soft KMeans yields any certificate on all 27 balanced panels. Every shuffled-label arm fails. Note the counterintuitive hidden K4/B32 vs K8/B32 result: the fixed number of labels covers a larger fraction of the smaller passive panel, so they anchor a larger fraction of its transitions. A calibrated classifier is not an inductive proof.

Logical incremental query cost per B is B*3 cached state advances or sum(prefix length + 3) for replay; both heads return 6B output bits. The diagnostic actually precomputes all forks for each panel, including oracle/control evaluation, and counts logical exposures per arm, not measured per-arm capture runtime. No matched-FLOP advantage claimed. The same behavioral outputs could be obtained from a black-box stateful API without exposing hidden coordinates.

## 3. Readout capacity and the initial-state bug

`readout_capacity.py` samples unique prefixes from 160 independent length-12 sequences; budget 32, 128, 512, and all 1,468 distinct prefixes (requested 1,536). Both classifiers get identical true teacher fork signatures, no remainder labels. Logistic regression C=10 vs a 64-hidden GELU MLP, AdamW .003, 300 updates. A separate 64-sequence length-12 extraction panel uses predicted states plus sparse outputs to fit transition tables; no fitting on that panel's true signatures except the separately reported initial-state anchor, which is obtained from the calibration teacher's empty-prefix query, counted as an extra fork when not already sampled. Another 128 length-64 sequences assess nonempty-state readout generalization. A separate 256 length-64 reference test and finite-state graph traversal certify extracted machines.

| Fork labels | Classifier | Fit labels | Nonempty length-12 readout | Length-64 readout | Certificates / 3 | With one initial-state anchor |
|---:|---|---:|---:|---:|---:|---:|
|32|linear|100|57.70|58.98|0|0|
|32|MLP|100|66.97|67.14|0|0|
|128|linear|100|91.58|91.68|2|2|
|128|MLP|100|97.24|99.02|0|3|
|512|linear|100|98.57|98.77|3|3|
|512|MLP|100|100|100|0|3|
|1468|linear|100|99.89|99.64|3|3|
|1468|MLP|100|100|100|0|3|

The MLP at B512 gets every nonempty state signature right across the tested length-12/64 trajectories but misclassifies the empty state on both heads across all three seeds (length-12 accuracy including empty = 12/13 = 92.31%). It received no empty-prefix calibration at B512; empty state is a special all-zero native vector, underrepresented when sampling distinct prefixes. Even at full calibration it misclassifies empty for some heads because that unique example is not sufficiently weighted. The anchor is an observed teacher response, not a reference remainder label; using it on all empty-prefix occurrences repairs every certificate at B128 and above. This is a concrete failure localization, not a claim of generalization from the same 128 examples to arbitrary operation families. The correction was chosen after observing these failures; independent confirmation remains due. Exact readout labels are not generally necessary (majority transition estimation can tolerate noise), and high average readout accuracy is not sufficient. Boundary, rare-transition, and action-conditional coverage tests must be explicit.

## 4. Active black-box factorization and executable extraction

`active_quotient.py`: three teachers, full output API (not the earlier sparse mask). Generate 32 random length-12 paired streams, flip all bits of one stream at a time, compare each output head (96 sequence instances, 1,152 recurrent time steps per teacher). The observed dependence matrix for seed 0 is [[.328125,0],[0,.341146]], input channels by output heads; every seed identifies the diagonal partition. This screen assumes a candidate independent two-head decomposition when changes are disjoint, not a general proof of causal independence. Coupled variables could evade a particular perturbation; the later machine certificate verifies this specific benchmark's functional decomposition against the reference.

Train a Mealy observation table with prefixes S, tests E, query cache, closure and consistency; approximate equivalence by up to 32 length-24 random words per refinement round, charging every queried teacher word including counterexamples. No state count, divisors or correct arithmetic transition supplied during fitting. Test the joint 4-symbol alphabet versus the discovered two separate 2-symbol alphabets (other stream fixed zero). Export machines and verify against references by exhaustive product-graph traversal after fitting. Exact certification applies to the extracted programs vs reference, not the original continuous GRU.

| Arm | Learned states | Teacher word queries, excluding dependency screen | Replayed teacher steps (mean, including random counterexample probes) | Total steps including screen | Certificates |
|---|---|---:|---:|---:|---|
| Joint |15|588|7,950|7,950|3/3|
| Factorization from behavior |3 + 5|206|3,378|4,530|3/3|

Factorization reduces teacher replay steps by about 43% including the screen. The 96 sequence instances from the screen must be added if comparing logical word calls (302 vs 588); batching changes physical API calls. Three teachers share the same reference task, so this is not three independent operation families. Full-output active extraction is an additional stronger control, not a same-budget comparison to sparse passive panels. Reject the claim that internals are necessary for this decomposition. Do not infer that all interacting causal variables are discoverable from output-head independence.

## 5. Native write-interface stress test

`interface_laws.py` loads the original frozen rank-8 operator, no refitting. For each seed and each pair of base/donor prefix lengths, 384 pairs with both abstract values different and 384 pairs with equal selected value but different other value; independent random suffix length 64. Check abstract single edit, duplicate assignment, overwrite same variable from a second donor, two variables edited in both orders, and same-value no-op. Targets are reference remainders, actual teacher outputs also checked on clean histories. Both registers' outputs must match over the full suffix. Donor and base can have different history lengths, unlike the training setup.

| Prefix lengths | Clean | Single edit | Overwrite | Two edits | Equal-value no-op |
|---|---:|---:|---:|---:|---:|
|16/16|99.74|98.70|98.78|96.70|99.39|
|4/4|99.83|97.14|97.83|94.01|98.18|
|64/64|99.74|98.09|98.00|97.66|98.78|
|4/64|100|97.40|97.66|94.53|98.18|
|64/4|99.91|96.88|96.44|94.53|98.44|
|128/128|99.83|98.61|98.44|96.27|99.57|

The projection P_j is orthogonal by construction, so repeated assignments and same-variable overwrites are algebraically idempotent for fixed donor and variable (up to floating point); matching outcomes do not establish learned semantics. The two learned 8-d subspaces are almost orthogonal (trace(P0P1) .024–.035; max canonical correlations .110–.130; Frobenius norm of commutator .219–.264), not exactly disjoint. Two-order agreement around 97–99% does not establish both orders are correct. Same-value edits have native state RMSE .448–.478 across panels even though downstream behavior is usually unchanged: the copy transports nuisance/history coordinates as well as the abstract variable. This is not by itself a defect if future equivalence is maintained, but it rules out interpreting the entire copied subspace as nothing more than the scalar remainder.

### Exhaustive short futures

`exhaustive_futures.py`: same archived rank-8 operators. For three seeds, prefix lengths 4 and 16, 128 changed and 128 same-value edit pairs each, enumerate ALL 4^5 = 1,024 joint input suffixes of length 5 per pair. Score teacher clean, native recombined-prefix oracle, and edited state. This produces 768 edit pairs of each kind, 1,572,864 pair/suffix cases per rank. It is exhaustive only for these sampled prefix pairs and bounded continuation horizon, not a global proof. Store first concrete counterexample per panel when clean and native oracle pass *every* suffix. No training on these counterexamples. `rank16_check.py` independently retrains the rank-16 operator with the preceding study's fixed 128 training triplets/500 updates; identical test panel.

| Edit type | Rank | Per-suffix exact | All 1,024 futures exact per pair | Counterexample among pairs whose clean and native oracle are fully qualified |
|---|---:|---:|---:|---:|
| changed |8|97.37|87.50|95/765|
| changed |16|99.14|95.83|32/765|
| same-value |8|99.34|95.83|31/761|
| same-value |16|99.69|98.05|14/761|

Clean and recombined oracle all-future success: changed 99.74% / 99.87%; same-value 99.61% / 99.48%. Some teacher errors are inherent; restricted counts above isolate edits that fail despite qualified clean and recombined alternatives. Example (seed 0, length-4 prefixes, variable 1 = div5): base joint input sequence [[0,0],[1,0],[0,1],[1,0]] yields (2,2); donor [[1,0],[0,1],[1,0],[0,0]] gives desired (2,4). Five all-zero input pairs should output [[1,1],[0,1],[1,0],[0,0],[1,1]]; rank8 produces [[1,1],[0,1],[1,0],[0,1],[1,1]]. The fourth div5 bit is wrong. Both clean and oracle pass all 1,024 words. Rank16 helps substantially but leaves valid counterexamples; not a sufficient correction. Multiple ranks and this test were exploratory, not independent confirmatory hypothesis tests.

## 6. Theory: what is identifiable, and what is worth preserving?

Define native state h, transition F(h,a), observable output g(h,a). On reachable states, define behavioral equivalence h~h' iff every admissible future word w produces the same output sequence. A deterministic quotient E must obey both output sufficiency and closure: g(h,a)=G(E(h),a), E(F(h,a))=T(E(h),a). A finite prefix/suffix table approximates this relation; distinguishing suffixes refine classes when closure fails. Without a sufficient test set this is not a proof. A learned readout is a proposal for an equivalence class, not a certificate. Separately qualify the initial state and coverage of all abstract state/action edges. The certificate is a property of the extracted machine relative to a reference, not its latent classifier.

Behavioral sufficiency does not uniquely identify causal factors. Counterexample: two binary registers (u,v) and invertible coordinates (p,q)=(u XOR v,v). With conjugated transitions/readouts they produce identical natural behavior for all inputs. An intervention on p alone corresponds to changing u; an intervention on q holding p fixed can change both u and v. Thus even complete ordinary future behavior, reconstruction and transition prediction are invariant under reparameterizations that change the meaning of a coordinate-level intervention. Specifying intervention families or additional structure is necessary; neither this example nor [Locatello et al.](https://proceedings.mlr.press/v97/locatello19a) proves all causal discovery impossible. [Brehmer et al.](https://proceedings.neurips.cc/paper_files/paper/2022/hash/fa567e2b2c870f8f09a87b6e73370869-Abstract-Conference.html) formalize a weakly supervised approach with assumptions on paired interventions. Our old JEPA could represent network identity with perfectly healthy variance; preventing collapse does not select a useful causal factorization.

For a proposed variable j and donor state d, define a native write W_j(h,d) and require E(W_j(h,d))=replace_j(E(h),E(d)). Test this relationship under future operations, no-op, overwrite, composition and held-out histories. A good native write need not reproduce exactly one native h (there may be many equivalent realizations). A minimal functional quotient need not preserve how a particular neural implementation performs the computation. If the scientific aim is mechanistic fidelity, specify intervention semantics and the mechanism-private state; don't equate the minimal I/O automaton with the teacher's unique internal algorithm. If the engineering aim is cheap acquisition, a behaviorally synthesized executable may be sufficient and should win if cheaper. Keep both questions separate.

### A narrower research hypothesis

1. Internal views might reduce the cost of discovering useful abstract transition constraints, by proposing candidate partitions and witness experiments. This is a testable amortization hypothesis, not an identifiability theorem. A stateful black-box API can also save prefix replay. Charge separately query count, teacher token/step count, full output information, activation bandwidth, fit/search FLOPs and deployment cost. In sparse API tests, do not artificially hide outputs that are actually available to both methods.
2. An intervention family which cannot be realized by an admissible input manipulation can distinguish observationally equivalent native mechanisms. Access is extra information, not a free improvement. Explicitly describe that access and compare costs. Exact output equivalence alone cannot distinguish such mechanisms.
3. Useful libraries need read AND write contracts, executable transitions and a counterexample generator. Instead of a pooled encoder predicting arbitrary activations, use neural proposals + constraint-based refinement: propose discrete/factorized states or typed relational variables, challenge with distinguishing futures and intervention failures, refine only the failed partition or interface. This connects to [counterexample-guided abstraction refinement](https://arxiv.org/abs/2207.00759). Internal features must beat a behavior-only proposer with the same refinement budget. Not implemented as a general CEGAR compiler in this audit.
4. The main claim remains lower cost to acquire an operation absent from a target recipient at matched functional, representational and causal fidelity. All current GRU edit recipients already know the task; this study does not prove education. Stop allocating compute to this finite-state family except as a regression test: active behavior already certifies the function, and further success here cannot establish a broad internal-information advantage.

### Next experiment with explicit stop rules

Use qualified teachers with interacting, not merely independent, relational state: a CLRS/InterpBench teacher with grounded internal edits or Qwen relational preflight. Hold out operation families and teacher architectures, not just input instances. First qualify an oracle abstraction/read/write interface, including reset/initial state, rare state/action pairs, same-value interventions and negative examples. If the oracle interface fails, stop and repair execution rather than train a larger encoder. Compare behavior-only active query synthesis / meta-learning, hidden-assisted proposal + same query refinement, ordinary activation distillation, and intervention-trained interface (DAS/DIITO baseline). If behavioral control reaches matched fidelity within the same cost, reject unique internal-view advantage on that family. If the recipient already knows the operation, label the result interface transfer rather than education. Only invest in amortized compiler training if the internals-assisted proposal reduces queries or compute on held-out families at fixed fidelity. Use adversarial or systematic counterexamples, not average scores alone. Finite-horizon success does not prove unrestricted RNN or LLM correctness.

## Reproduction and limits

Python 3.13 / torch 2.10.0+cpu / numpy / scikit-learn. Run from a directory containing both the prior `factorized-fidelity` source and checkpoints (`product.py`, `product_extract.py`, `product_bottleneck.py`, `product_causal.py`, `product_interchange.py`, `transfer.py`, `product-{0,1,2}.pt`, `interchange-{0,1,2}.pt`), and this audit's six scripts. The previous committed `product-checkpoints.zip` contains the checkpoints. `results.zip` contains all new per-panel JSONs, exported active machines, bounded counterexamples and rank16 checkpoints. Scripts write results next to themselves; no network needed.

```
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python partition_repair.py --seeds 0 --budgets 4 8 16 32
python partition_repair.py --seeds 1 2 --budgets 4 8 16
python readout_capacity.py
python active_quotient.py
python interface_laws.py
python exhaustive_futures.py --seeds 0 1 2
for seed in 0 1 2; do python rank16_check.py --seed "$seed"; done
```

`partition_repair.py` resumes completed panels; the stored time is the elapsed time of the last invocation, not total runtime. Initial interrupted longer-budget runs were resumed; no balanced K64 panel completed, and no K64 result is claimed. Rank16 seed runs saved separately. All findings are small, controlled, within the same known operation family. The dependency screen is not a learned disentanglement algorithm, reference certs are not neural equivalence proofs, calibration and counterfactual target access differ across experiments, and no end-to-end acquisition cost or large-model result has been demonstrated. Code changes adding budget/seed CLI arguments were made after the results to make the actual run design reproducible. No main/cloud branch modifications.
