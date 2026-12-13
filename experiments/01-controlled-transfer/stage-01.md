# Stage 1 — Associative recall and procedural grid fixtures

## Architecture–computation atlas

The first experiment measures associative recall. Each sequence contains distinct key–value pairs followed by a query key. An exact lookup gives the target value. The Set MLP, GRU, and transformer train on 4-, 6-, and 8-token sequences. They share held-out evaluation batches at those lengths and at 12 and 16 tokens. Training excludes evaluation examples even when their key–value pairs appear in a different order.

```sh
uv venv --python 3.13
uv pip install -r requirements.txt
.venv/bin/python -m atlas
```

The default [configuration](../../configs/binding.yaml) runs three seeds per architecture on one CPU thread. It saves accuracy and loss by length, examples and tokens seen, parameter counts, and training time in `runs/binding/atlas.sqlite3` and `runs/binding/metrics.parquet`. Each scheduled checkpoint saves model weights in Safetensors and AdamW state in a separate file. Re-running the command resumes from the last recorded checkpoint. Pass `--until-step 100` to pause after the first checkpoint for every trial. Optional `--device mps` and `--device cuda` paths depend on local hardware and PyTorch support. The CPU path has been exercised.

The first CPU run used 76,800 training examples per seed. Final accuracies are means across the three seeds. The reported sample counts are from the first scheduled checkpoint where every seed cleared 95% accuracy at both longer lengths.

| Model | Parameters | 4–8 tokens | 12 tokens | 16 tokens | Examples to 95% |
| --- | ---: | ---: | ---: | ---: | ---: |
| Set MLP | 3,184 | 100% | 100% | 100% | 38,400 |
| GRU | 6,960 | 23.54% | 9.21% | 5.70% | Threshold unmet |
| Transformer | 10,160 | 100% | 100% | 100% | 25,600 |

The Set MLP receives the query alongside each pair as an architectural prior. This pilot used a shared optimizer configuration and training-example budget. The models differ in parameter count, and the run did not include architecture-specific tuning or a matched-FLOP comparison.

## Stage 1 binding mechanism probes

```sh
.venv/bin/python -m atlas.probe
```

The probe reads the Set MLP and transformer checkpoints at steps 100 and 600. It uses 1,024 fresh cases per sequence length (8 and 16) with a separate seed. For the value controls, the same previously unused value replaces either the queried value or a distractor value. For the transformer routing intervention, the probe brings in the relative attention weights over pairs from a different query on the same input. It keeps the original value vectors, query residual, and attention weight on the query token.

| Intervention at step 600 | Expected prediction | Mean accuracy at 16 tokens |
| --- | --- | ---: |
| Set MLP, zero the matched pair’s activation | Original value | 0.29% |
| Set MLP, zero a distractor pair’s activation | Original value | 100% |
| Set MLP, patch the matched pair’s activation from the value edit | Replacement value | 100% |
| Set MLP, patch the distractor’s activation from the value edit | Original value | 100% |
| Set MLP, patch the two affected pair activations from a query edit | Value for the new query | 95.87% |
| Transformer, zero both query-position attention head outputs | Original value | 7.00% |
| Transformer, patch routing in both heads from a query edit | Value for the new query | 99.32% |
| Transformer, patch the matched pair’s value vectors | Replacement value | 99.97% |
| Transformer, patch a distractor pair’s value vectors | Original value | 100% |

Both models had 100% clean accuracy at step 600 across three seeds. The matched pair’s activation was necessary for the Set MLP under zero ablation. In the transformer, changing pair routing was sufficient to switch the retrieved value while keeping the value vectors fixed. Patching only the matched value vectors also switched the output with routing held fixed. At step 100, patching transformer routing reached 14.71% on the same cases. These are within-model interventions on associative recall.

The per-seed results, baseline-correct subsets, logit margins, attention statistics, and checkpoint hashes are in `runs/binding/mechanisms.parquet`.

## Procedural grid benchmark

Grid programs select a four-connected, same-color object, apply a sequence of transformations, and render that object alone. `Program.trace` exposes intermediate object states. The generator uses Python’s standard library and supports matching execution and induction tasks.

```sh
mkdir -p runs/grid
python3 -m reasoning_tasks --split composition --mode execution --count 100 --seed 0 > runs/grid/composition-execution.jsonl
python3 -m reasoning_tasks --split composition --mode induction --count 100 --seed 0 > runs/grid/composition-induction.jsonl
```

Execution inputs contain the generating program. Induction inputs contain demonstrations and a query grid. Each record stores the expected query output in `target`, outside the model’s `input`. Matching generation options produce the same task IDs, query grids, and targets across modes.

| Split | Evaluation condition |
| --- | --- |
| `train`, `iid` | Same grammar and grid sizes with separate random streams |
| `composition` | A selector–transform pairing excluded from training |
| `depth` | Three or four transforms instead of one or two |
| `size` | 13–15 cells per side instead of 8–10 |
| `representation` | Sparse shape and cell coordinates |
| `operation` | Topmost-object selection, an operator held out from training |

Run `.venv/bin/python -m pytest -q` to check exact labels, split rules, and checkpoint replay.
