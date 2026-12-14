# Controlled follow-up

These laptop runs test the [preservation, acquisition and transfer protocol](../06-composable-faculties/research-program.md) before advancing to the CLRS and ARC curriculum. Reported aggregate accuracies pool exact counts across seeds 44–46 unless otherwise stated. The JSON output retains each seed, family, and round. [Per-seed metric table](../../runs/process/research-program.parquet)

## Preservation and Theta compatibility

The released Theta-200M checkpoint at revision `1ca50ef01360affdefa2f704371f9d51ba7291d8` passed a fresh native round-trip audit on four independently fitted array MLPs. The source packing was exact. Decoded tensors retained the native keys, shapes, and dtypes, were finite, and loaded strictly. Relative weight error ranged from 11.3% to 15.6%. The four reconstructions kept the teacher's measured functional scores. This qualifies the array MLP layout with `wsl-theta` `1.0.3.dev2+gc9470aa79`; CLRS and mdlARC layouts require their own checks. [Released checkpoint](https://huggingface.co/weightspacelabs/theta-200M)

The [matched-population comparison](theta-comparison.md#matched-pretraining-population) remains the local weight-reconstruction reference. Both original encoders trained on the same 144 independent teachers. The new weight-only functional arm below uses a different objective and reports a separate comparison.

## Sequential acquisition and independent modules

Three wholly withheld families arrive in rotated order across seeds. Each current primitive gets 32 ordinary transitions and 32 associated edited transitions. The shared rank-four adapter sees the current family and either familiar evidence alone or the same familiar bank plus the original evidence for previously acquired families. The conventional modular baseline independently fits fixed-size graph transitions on the same standalone evidence and freezes each completed module. All arms execute the same graph architecture. The frozen compiler receives the support observations and makes zero parameter updates. The test retains 125 starting states outside primitive training.

The composition panel samples new programs of three, four, and six steps, with a current-family operation inserted among already available operations. The active subset contains queries where skipping the current family would change the final array. For three and four steps, the inferred-order arm is given the correct primitive identities in unordered form and ranks all permutations against support endpoints. These programs use distinct primitive identities. The arm makes a fresh prediction on disjoint query starts. An exact interpreter identifies support cases where only one ordering fits. Six-step execution uses supplied order. This sequence assembler has no learned branch controller.

| Arm | Active, 3 steps supplied | Active, 4 steps supplied | Active, 6 steps supplied | Active, 4 steps inferred | Unique 4-step orders found | First-family retention after all three |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen compiler | 36.4% | 31.2% | 31.3% | 24.0% | 9/37 | 38.7% → 38.7% |
| Adapter, familiar replay | 75.6% | 69.7% | 66.1% | 70.5% | 30/37 | 90.1% → 28.1% |
| Adapter, familiar and prior-family replay | 84.7% | 84.8% | 82.3% | 84.5% | 37/37 | 90.1% → 87.7% |
| Independently fitted modules | 87.8% | 85.7% | 79.4% | 85.9% | 36/37 | 90.7% → 90.7% |

The six-step replay adapter advantage over ordinary modules was 41/1,417 active queries. The short programs favored the modular baseline. Ordinary modules retained their first family by construction, and shared adaptation without prior-family replay lost most of its initial capability. Frozen conditional copy already reached 504/510 changed-state transitions. A family can be absent from pretraining yet remain close to the learned operation basis. Newly acquired modular accumulation was harder for both learned approaches.

### Cost and amortization

| Arm | Initial training wall / CPU | Three acquisitions wall / CPU |
| --- | ---: | ---: |
| Frozen compiler | 37.36 s / 34.66 s | 0 s / 0 s |
| Adapter, familiar replay | 37.36 s / 34.66 s | 2.18 s / 1.99 s |
| Adapter, familiar and prior-family replay | 37.36 s / 34.66 s | 2.32 s / 2.13 s |
| Independent modules | 0.69 s / 0.54 s | 0.48 s / 0.45 s |

These are mean phase times on an Apple M2 using one PyTorch thread. Initial compiler training includes the historical symbolic teacher generation inside its training loop. Modular initialization fits the familiar standalone bank. Bank generation, encoder calls and compilation are recorded separately in the JSON. Each acquisition fits the same 120 updates with different per-update computation and replay volume. The warmed common graph runtime executes 384 six-step queries per timed batch. On seed 44 it took 62.8 ms for 20 batches, with 9.09 million profiler-attributed forward FLOPs per batch. This count covers PyTorch-supported matrix operations and excludes uncounted operations, training, routing search, and encoder calls. The short supplied and inferred regimes give no measured cost crossover at comparable accuracy and retention.

## Weight, process, and predictive-state ablations

For each seed, 96 programs supply two independently trained MLP implementations per program. Each arm uses the same training teachers, supports and queries for a given seed. Weight-only, process-only, and fused models use the same compiler and functional targets. Missing modalities are zeroed before fusion. The predictive arm also learns an explicit state encoder, predicts latent transitions conditioned on the operation code, decodes an open-loop state trajectory, and learns to resume after an edit. The state encoder is anchored by state reconstruction. Step boundaries and schedule remain supplied. The alignment statistic compares the same operation under independently trained weights and different support queries with a shifted-teacher slot where the operation differs.

| Evidence | Predictive objective | Compiled composition | Compiled unseen primitive | Compiled edited pair | Latent exact multistep trace |
| --- | --- | ---: | ---: | ---: | ---: |
| Weights | Off | 17/384 | 22/384 | 0/384 | — |
| Weights | On | 11/384 | 12/384 | 0/384 | 0/384 |
| Process | Off | 61/384 | 36/384 | 12/384 | — |
| Process | On | 58/384 | 46/384 | 10/384 | 3/384 |
| Fused | Off | 14/384 | 13/384 | 0/384 | — |
| Fused | On | 24/384 | 20/384 | 0/384 | 0/384 |

At 480 updates the predictive objective increased the process-only unseen-primitive score and reduced its composition and paired scores. Its exact standalone latent continuation score after an edit was 102/384 on familiar-operation compositions, with 27/384 one-step predictions exact. Open-loop exactness remained low. For process-only codes without predictive supervision, mean cosine was 0.918 across independent teachers implementing the same operation and 0.284 across unlike operations. This measures alignment within one teacher architecture. Shuffling the weights in the predictive fusion arm reduced composition recovery from 24/384 to 8/384, while the process-only control recovered 61/384. Fusion used matched weights in this implementation and yielded lower functional accuracy than the process-only arm.

At a separate cap of six process-CPU seconds per arm, without predictive supervision, weight-only, process-only, and fused models recovered 13/384, 47/384, and 19/384 familiar-operation compositions. The corresponding unseen-primitive counts were 24/384, 53/384, and 15/384. The respective update ranges across seeds were 544–745, 406–510, and 350–482. Under the cap, shuffling the hybrid's weights reduced its composition score to 9/384 and swapping its process support reduced the score to 18/384. This fusion design did not improve on the process-only arm at either budget. The experiment fixes control flow and teacher architecture, so it does not establish alignment across architectures or context-dependent branch discovery.

## Transfer into graph recipients

Three independent runs reproduce the MLP-to-graph experiment on held-out compositions. All arms use the same graph target. The compiler had seen that target architecture during pretraining. Per-program controls and independently trained step modules see the same 12 neural teacher support trajectories and edited transitions as the compiler. The independent modules receive the step boundaries and compose their transitions in the supplied order. The full procedural graph control has access to the reference algorithm and a larger label budget.

| Graph recipient | Final output exact | Trace exact | Edited continuation exact |
| --- | ---: | ---: | ---: |
| Compiled graph | 2,220/2,304 | 2,213/2,304 | 2,222/2,304 |
| Endpoints | 218/2,304 | 0/2,304 | 31/2,304 |
| Traces | 1,112/2,304 | 931/2,304 | 1,212/2,304 |
| Traces and edits | 1,619/2,304 | 1,521/2,304 | 1,653/2,304 |
| Independent graph step modules | 1,584/2,304 | 1,497/2,304 | 1,599/2,304 |
| Procedural labels | 2,304/2,304 | 2,304/2,304 | 2,304/2,304 |

The compiler matched 96.4% of teacher outputs from limited evidence. Compiler pretraining averaged 38.60 s and independent teacher training 0.81 s per seed. After observations were available, graph specialization averaged about 1 ms for the compiler and 0.72 s for the independently fitted modules. The direct procedural baseline averaged 1.61 s and reached exact recovery. Its evidence privileges prevent treating those timings as a universal comparison. Deployment of a compiled graph processor is tested here. Integration into a pre-existing host and transfer into a previously withheld target architecture are still open.

## External curriculum readiness

The [CLRS and binding corpus](corpus.md) supplies 512 verified algorithm trajectories and 64 matched neural binding cases. The new RE-ARC export adds 224 verified, distinct grid pairs from seven pinned generator/verifier tasks. Four training IDs exercise rotation, mirror, and recoloring. Three held-out IDs exercise a mirror composition, rotation and concatenation, and a symmetry-dependent branch. The export captures native grid and scalar intermediates from the verifier. The split is by task ID for curriculum development. Family-held-out claims require an alias audit and separate confirmatory task selection. CLRS and RE-ARC neural reconstruction and the mdlARC processor experiment remain unrun. [RE-ARC source](https://github.com/michaelhodel/re-arc/tree/e5b7f1d06362a76f9d3b8c25154ff1fafca897ce)

## Reproduce

```sh
.venv/bin/python -m atlas.process.sequential
.venv/bin/python -m atlas.process.representations
.venv/bin/python -m atlas.process.representations --steps 1500 --cpu-budget 6 \
  --without-predictive --out runs/process/representations-cpu-matched.json
for seed in 44 45 46; do
  .venv/bin/python -m atlas.process.neural_teacher --seed "$seed" \
    --out "runs/process/neural-transfer-$seed.json"
done

runs/emergence/theta-env/bin/python -m atlas.process.theta_compatibility --device mps

mkdir -p runs/iteration6/upstream
git clone https://github.com/michaelhodel/re-arc.git runs/iteration6/upstream/re-arc
git -C runs/iteration6/upstream/re-arc checkout e5b7f1d06362a76f9d3b8c25154ff1fafca897ce
uv venv --python 3.13 runs/process/re-arc-env
uv pip install --python runs/process/re-arc-env/bin/python 'matplotlib==3.11.2'
MPLBACKEND=Agg PYTHONHASHSEED=0 runs/process/re-arc-env/bin/python -m atlas.process.rearc
.venv/bin/python -m atlas.process.program_metrics
```

Use the existing [Theta setup](theta-comparison.md#reproduce) to populate the pinned checkpoint. The compatibility CLI also supports CPU. Exports and metric ledgers default to `runs/process/`.
