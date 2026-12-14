# Process reconstruction pilot

Can a code inferred from a few observations generate an executable specialist that preserves how a program responds to a change in its intermediate state? The CPU experiments start with a finite symbolic teacher and then observe independently trained MLP teachers on withheld compositions. The [reasoning corpus](corpus.md) collects CLRS and existing neural binding evidence for subsequent experiments.

The [compare-exchange follow-up](acquisition.md) tests acquisition of an operation absent from pretraining and separates the effects of intervention evidence and training losses.

The [Theta comparison](theta-comparison.md) tests reconstruction of the same independently trained teachers from weights and from functional observations and documents the standalone inference interface.

The [external CLRS study](clrs-discovery.md) replays released reasoners and tests native preservation, held-out recipient execution, and full-checkpoint and activation evidence. Its [discovery protocol](../06-composable-faculties/discovery.md) separates evidence access from the learning objective.

The [research program](../06-composable-faculties/research-program.md) separates preservation, acquisition, and transfer. Its [controlled follow-up](program-results.md) tests sequential acquisition, an independent module baseline, and weight/process and predictive-state ablations.

## Setup

Each program runs three operations on a four-cell array of values from 0 to 4. The training vocabulary includes copying between cells, permuting cells, and incrementing individual values modulo five. A set encoder observes 12 support examples and emits three latent codes. A recurrent graph executor and an architecture-conditioned hypernetwork share the codes. The hypernetwork generates the weights of three successive transition modules for either an MLP or a graph network. The compiled module takes query states and its generated weights.

The full condition sees ordinary transitions and the effects of one-cell replacements in the support set. Its objectives cover final outputs, intermediate states, one-step intervention effects, and the final output after resuming from an edited state. The trace-only condition drops intervention evidence and losses. The direct hypernetwork sees input-output pairs and trains on final outputs. Per-program controls fit the same specialist architectures from random initialization for 80 steps, using either the support endpoints or the teacher's intermediate states. These controls share support sets and query inputs. Training compute differs across conditions.

The experiment reserves 125 of the 625 inputs for evaluation queries. Each reported seed evaluates 64 programs and 32 queries per program in each panel.

| Panel | Held out from training |
| --- | --- |
| Familiar primitives | Exact program sequences made from seen primitives |
| Held-out composition | Every permutation → increment → copy sequence, plus every training candidate with the same final function on all 625 inputs |
| Held-out comparison | Programs containing compare-exchange, an operation family absent from training |
| Identical traces | Pairs of programs that first copy one cell to another and then read either the source or destination into a third cell. Their ordinary traces coincide on every input. Editing the destination immediately after the first copy causes their required continuations to differ. |

The paired score requires both programs to produce their respective correct final arrays from the same edited state. Output and trace scores use free rollouts and require every cell in the final array or full trace to match. Intervention accuracy also uses a free rollout, starting from the edited state.

## Results

The CPU pilot used 5,844 training programs and three seeds. The table pools exact counts across seeds. The first three columns score ordinary final outputs. The last column scores both outputs after a single shared state edit.

| Model and evidence | Familiar primitives | Held-out composition | Held-out comparison | Both paired continuations correct |
| --- | ---: | ---: | ---: | ---: |
| Executor, full | 89.4% | 89.2% | 37.5% | 62.4% |
| Generated MLP, full | 95.1% | 95.0% | 39.3% | 78.4% |
| Generated graph, full | 96.2% | 96.4% | 39.8% | 78.3% |
| Generated MLP, ordinary traces | 94.0% | 93.2% | 39.4% | 0.0% |
| Generated graph, ordinary traces | 95.1% | 95.6% | 39.9% | 0.0% |
| Direct hypernetwork, endpoints | 4.9% | 2.6% | 5.3% | 0.0% |
| Direct graph hypernetwork, endpoints | 4.7% | 1.6% | 6.6% | 0.0% |
| Per-program MLP, endpoints | 12.7% | 6.2% | 8.6% | 0.0% |
| Per-program graph, endpoints | 28.0% | 6.7% | 19.6% | 0.0% |
| Per-program MLP, trace distillation | 18.7% | 12.1% | 12.5% | 0.0% |
| Per-program graph, trace distillation | 55.7% | 45.0% | 46.2% | 0.0% |

The full MLP answered both members correctly in 2,408 of 3,072 paired trials. The full graph specialist did so in 2,405 trials. Each trace-only encoder receives identical evidence for the two members of a pair, so the two generated specialists make the same prediction. The full condition changes both the available evidence and the training objective. This design measures their joint effect.

Both generated specialists reconstructed most held-out compositions when given their aligned traces. On the unfamiliar compare-exchange family, the per-program graph distilled from traces outperformed the generated graph. The per-program baselines and the amortized compiler use different compute budgets. The comparison measures accuracy under the budgets above.

## Neural teacher experiment

In the follow-up, independently trained MLPs implement 24 compositions excluded from compiler training. Each teacher learns three transitions from procedural labels. The previously trained compiler receives only the teacher's predicted transitions and responses to state edits on 12 support inputs. It generates a graph specialist, which is scored on 32 new queries per composition. The target graph architecture was used during compiler training. The experiment uses a single training seed.

Three random-init graph controls fit each program from the same teacher evidence under different supervision budgets. A fourth control gets as many procedural transition labels as the MLP teacher. Its result measures the cost and accuracy of training directly when the reference algorithm is available.

| Model | Exact output | Exact trace | Exact after edit |
| --- | ---: | ---: | ---: |
| Independently trained MLP teacher | 768/768 | 768/768 | 768/768 |
| Compiled graph specialist | 753/768 | 751/768 | 755/768 |
| Graph trained from teacher endpoints | 83/768 | 0/768 | 14/768 |
| Graph trained from teacher traces | 403/768 | 342/768 | 439/768 |
| Graph trained from teacher traces and edits | 555/768 | 531/768 | 569/768 |
| Graph trained from procedural transition labels | 768/768 | 768/768 | 768/768 |

The compiled graph matched the teacher on 98.0% of final outputs. With trained teachers and compiler in memory, collecting observations and compiling all 24 graph specialists took 3.5 ms in this run. Fitting graph specialists to the same traces and edits took 1.63 s after observation. Compiler training took 39.73 s and teacher training took 0.76 s. Direct graph training with procedural transition labels took 1.59 s and reached 100% accuracy. The time advantage here applies to deployment after the compiler and teachers have been trained.

## Reproduce

```sh
.venv/bin/python -m atlas.process.experiment
.venv/bin/python -m atlas.process.neural_teacher
.venv/bin/python -m pytest -q tests/test_process.py
```

The runners record settings and results in `runs/process/pilot.json` and `runs/process/neural-teacher.json`. The tests check the composition split, the paired intervention construction, and execution of serialized specialist weights without the encoder.

This command exports the two seed-44 specialists alongside example inputs and reference outputs.

```sh
.venv/bin/python -m atlas.process.experiment --seeds 44 \
  --export-dir runs/process/specialists --out runs/process/export-check.json
```

The exported state dictionary can run against any integer tensor shaped `[queries, 4]` with values 0 through 4.

```python
import torch
from atlas.process.models import ARCHITECTURES, Specialist

checkpoint = torch.load("runs/process/specialists/44/mlp.pt", weights_only=True)
architecture = next(arch for arch in ARCHITECTURES if arch.name == "mlp")
specialist = Specialist(architecture, checkpoint["weights"])
outputs = specialist(torch.tensor([[1, 2, 3, 4]]))[:, -1].argmax(-1)
```

After loading the exported weights into fresh modules, both seed-44 specialists matched all eight reference outputs for the example program, which repeats the same cell copy three times.

## Scope

The program length and state interface are supplied. The encoder receives observations aligned to step boundaries. Both generated target architectures are present during training. The experiments use finite array programs. Specialist reconstruction on CLRS, held-out target architectures, ARC evaluation, and frozen-language-model implantation remain open.
