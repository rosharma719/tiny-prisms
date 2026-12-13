# Iteration 3 laptop feasibility

The sprint used released TRM, mdlARC, Theta-200M, and SmolLM2 weights on a 16 GiB Apple M2. The frozen donor runs, adapter-interface check, and reconstruction controls establish local feasibility. The transfer gate remains closed while a defensible donor holdout is missing. [Replay methodology and eligibility](donor-replay-methodology.md)

## Asset verification and exposure

The [asset lock](../../configs/iteration3_assets.json) records release and upstream revisions, license metadata, sizes, and checksums. Initial verification covered the 2.47 GB ARC-AGI-2 TRM release, the 910 MB mdlARC checkpoint, its 182 MB puzzle archive and 41 MB generator archive, the 865 MB Theta model, and the 269 MB SmolLM2 weights. The later language recipients and the published Theta population embeddings are pinned. The PyTorch loaders use tensor-only deserialization, with specific NumPy array types allowed for mdlARC’s archived RNG state.

| Dataset | Provenance result | Use in this sprint |
| --- | --- | --- |
| ARC-AGI-2 public | TRM’s published recipe uses demonstrations from all 120 public evaluation tasks. mdlARC’s checkpoint metadata names the released archive by checksum, includes both ARC-AGI-2 source splits, and specifies all solved pairs. All 120 public families are in that archive, and the original puzzle payloads contain all 167 public query-answer pairs | Frozen inference, recurrence, and tracing |
| ConceptARC | All 160 task IDs appear in TRM’s documented concept corpus | Provenance check |
| RE-ARC | 391 of 400 parent IDs match each donor’s known sources. The same nine are missing by exact ID. Semantic duplicates and aliases still need review | Provisional released-instance comparison |
| Separate transfer holdout | ARC-TGI, CURI, MLC, ACRE, and reserved Reasoning Gym categories are pinned as sources for qualification | Transfer comparisons remain gated |

The mdlARC archive contains 161,798 instances in 3,826 families. Matching the archive digest to the checkpoint metadata establishes the training source. Per-example sampling history was unavailable. ARC Prize’s 6.2% TRM replication and the published mdlARC competition scores use different inference pipelines. [TRM verification](https://huggingface.co/arcprize/trm_arc_prize_verification) · [mdlARC release and training specifications](https://github.com/mvakde/mdlARC/tree/79fc7bbd8fb7cc109cc9326cb5601b436a94cc75/specs/paper/kaggle_d1024)

## Frozen donors

The public smoke selected the eight shortest shared tasks by demonstration and query-input size. It has 12 query grids. The TRM smoke used the upstream mean puzzle embedding as the fallback for an unavailable checkpoint-specific identity map, with one unaugmented view and no test-time updates. It was 0/12 at one and four outer steps. At four steps the median on MPS was 1.49 seconds per query, and peak process RSS was 2.41 GiB. A CPU diagnostic at one step on the first two queries took a median of 34.0 seconds per query. The TRM result applies to the fallback interface used here.

The mdlARC experiment used the official cached decoder in eager mode, with one native identity view and no test-time updates. The 96-token latency cap could only accommodate four of the 12 reference grids. Accuracy below includes all 12 queries, with capped attempts counted as failures. The two-task calibration subset had three query grids, all within the cap. It also exercised the full depth sweep and captured traces at each depth.

| mdlARC loops | Exact grids | All queries correct per task | Capped queries | Generated tokens/s |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0/12 | 0/8 | 9 | 26.9 |
| 2 | 2/12 | 1/8 | 9 | 22.8 |
| 3 | 2/12 | 1/8 | 8 | 14.1 |
| 6 | 3/12 | 2/8 | 8 | 10.2 |
| 12 | 3/12 | 2/8 | 8 | 7.8 |

Six and twelve loops solved three of the four queries within budget. The full sweep took 409 seconds and used 1.70 GiB peak process RSS. MPS driver allocation sampled after each depth peaked at 1.20 GiB. Eight-token CPU checks at two loops took about 20 seconds per query, including prefill. These throughput measurements include prefill and reflect concurrent experiments on the laptop.

On RE-ARC, the six-loop checkpoint solved **8/8** generated queries at 144 tokens. This includes 4/4 from known shared parent IDs and 4/4 from parent IDs absent from both source lists. The first run at 96 tokens returned 5/8 because the other three reference grids require 110, 120, and 132 tokens. The comparison has four source families per group, three short demonstrations per family, and one query per family. The selected cases come from released data and can still share rules or transformed ancestors with training. This is evidence of solving generated instances that needs a stronger family audit before confirmation.

### Trace format

The cached decoder calls the recurrent blocks through their cached-forward method. The instrumentation records the residual after each of physical blocks 2–5 at the final prompt position for each query. It saves the 1,024-dimensional state and its 14-way readout from the existing final norm and output head. These intermediate readouts can support rule probes and counterfactual patches after a defensible holdout is locked.

## Theta reconstruction

Theta-200M ran on CPU. Its local Qwen LAPE vectors used the original donor tensor names and shapes. Each run replaced a single tensor, restored its original value afterwards, and compared with three seeded isotropic perturbations at the same Frobenius error and a separately budgeted rank-truncated SVD.

| Donor tensor | Shape | Theta relative error | SVD relative error | Theta CPU round trip |
| --- | --- | ---: | ---: | ---: |
| TRM recurrent attention output projection | 512 × 512 | 47.2% | 68.2% | 18.4 s |
| TRM output head | 12 × 512 | 29.7% | 46.3% | 3.9 s |
| mdlARC recurrent target/demo gate | 16 × 1,024 | 43.4% | 81.2% | 9.6 s |
| mdlARC output head | 14 × 1,024 | 27.5% | 30.2% | 8.7 s |

The TRM full-grid baseline was 0/5. All perturbation conditions also scored 0/5, so exact accuracy was at the floor. Theta’s output-head reconstruction reproduced four of the five original predicted grids, against two or three for the three matched-noise draws and zero for SVD. The recurrent projection produced zero exact agreement for all interventions.

For mdlARC's five-query first-color test, the original, Theta, and every distortion-matched random draw scored 5/5 for both tensors. SVD on the output head scored 2/5. Output-head Theta changed the first-token distribution by mean KL 0.0006 nats, compared with 0.0001–0.0004 nats for matched noise. These five-query results measure early output sensitivity and lie at the accuracy ceiling for most conditions.

The six-loop full-grid comparison used three queries whose reference outputs fit the 96-token cap. The original, both Theta reconstructions, and all six matched-noise controls each solved 2/3 and gave the same three grids. SVD solved 3/3 for the recurrent gate and 0/3 for the output head. This small exposed diagnostic supplies no functional advantage for Theta over matched noise. The PCA and refinement arms remain conditional on an informative comparison set.

## SmolLM2

| Device and precision | Generation rate over 24 new tokens | Peak process RSS |
| --- | ---: | ---: |
| CPU FP32 | 13.3 tokens/s | 1.11 GiB |
| MPS FP16 | 9.5 tokens/s | 0.86 GiB |

MPS reported 1.06 GiB of driver allocation after generation. These measurements cover a single prompt. On CPU, all five adapter conditions reduced loss on the same ARC training example after four updates. They used 7,488 input-only parameters, 99,456 output-only LoRA parameters, 230,400 attention LoRA parameters, 380,160 MLP LoRA parameters, and 610,560 standard LoRA parameters. This verifies the gradient paths. The budgets differ, and the evaluation reused the training example. The output-only adapter stayed unmerged so the tied input embedding remained frozen.

## Reproduce

Run from the repository root. The asset command downloads the laptop-sprint files. LAPE generation requires `llama-server` and the pinned Qwen3-Embedding-8B Q8 checkpoint. It reuses the validated local producer from Iteration 2 for the four layer descriptions.

```sh
uv venv --python .venv/bin/python runs/iteration3/venv
uv pip install --python runs/iteration3/venv/bin/python -r configs/iteration3-requirements.txt
python3 -m atlas.iteration3.assets
python3 -m atlas.iteration3.assets --verify-only
python3 -m atlas.iteration3.provenance
runs/iteration3/venv/bin/python -m atlas.iteration3.language --device cpu
runs/iteration3/venv/bin/python -m atlas.iteration3.language --device mps
runs/iteration3/venv/bin/python -m atlas.iteration3.adaptation --device cpu
runs/iteration3/venv/bin/python -m atlas.iteration3.donors trm --device mps
runs/iteration3/venv/bin/python -m atlas.iteration3.donors trm --device cpu --count 1 --depths 1
runs/iteration3/venv/bin/python -m atlas.iteration3.donors mdlarc --device mps
runs/iteration3/venv/bin/python -m atlas.iteration3.donors mdlarc --device cpu --count 1 --depths 2 --max-tokens 8
runs/iteration3/venv/bin/python -m atlas.iteration3.donors mdlarc --device mps --cohort rearc --count 4 --depths 6 --max-tokens 144
runs/iteration3/venv/bin/python -m atlas.iteration3.reconstruct prepare-lape
runs/iteration3/venv/bin/python -m atlas.iteration3.reconstruct mdlarc --device mps
runs/iteration3/venv/bin/python -m atlas.iteration3.reconstruct mdlarc --device mps --count 2 --full-grid
runs/iteration3/venv/bin/python -m atlas.iteration3.reconstruct trm --device mps
.venv/bin/python -m pytest -q
```

Run JSON, input provenance, and hidden-state tensors are under `runs/iteration3/`. Upstream clones are excluded from local pytest discovery. Use the recorded precision and device when reproducing speed.

The repository suite passed all 61 tests. The trace validation covered 12 inputs at every loop depth, with finite states and readouts in the expected block order.
