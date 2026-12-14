# Tiny Prisms

Experiments on whether a learned reasoning computation can be reused by another model. The work starts with controlled synthetic tasks, then studies released reasoning models and tests whether an ARC specialist can contribute to a pretrained language model.

## Experiments

| Phase | What was tested | Main finding |
| --- | --- | --- |
| [01 · Controlled transfer](experiments/01-controlled-transfer/) | Nine stages, from associative recall through specialist implantation, algebra transfer, and multi-scale training | Frozen specialists sped up some small tasks. Direct weight transfer became unreliable after the models trained independently. |
| [02 · Learning dynamics](experiments/02-learning-dynamics/) | Extended training on guarded proofs, width and optimization controls, and forecasts of capability acquisition | Longer training qualified the wide proof model. The tuned narrow model failed to sustain a pass. Forecasting the time of acquisition remained inconclusive. |
| [03 · Pretrained reasoners](experiments/03-pretrained-reasoners/) | Released ARC checkpoint replay, language-model qualification, causal interventions, and evidence-use tests | Some interventions switched familiar rules in frozen mdlARC. Transfer across withheld rule families and into SmolLM2 remained limited. |
| [04 · Mechanism transfer](experiments/04-mechanism-transfer/) | Matched views, causal interchange, regression updates, recurrent routing, and retention | A learned update function transferred in controlled settings. Its advantage over ordinary pretraining depended on the target. |
| [05 · ARC-to-language graft](experiments/05-arc-graft/) | Frozen Looped mdlARC connected to Qwen3-0.6B, state-recovery and [decoding audits](experiments/05-arc-graft/native-decoding-audit.md), a bounded graft budget, and operation codes extracted from mdlARC's recurrent states | No learned graft solved a held-out case. Qwen copies supplied grids exactly without demonstrations but not with them. Operation codes carried some task-specific information but made at best 4 of 192 held-out outputs exact, against 180 with the demonstrations. |
| [06 · Composable faculties](experiments/06-composable-faculties/) | A weight-space census of 90 Cold Attention CLRS-30 networks, with verified parameter symmetries, activation similarity on shared probes, and external CLRS reconstruction and transfer | Released Theta's pooled latents retrieved 0% of same-algorithm networks, against 71% for weight spectra, because they change under function-preserving reorderings. Activations after eight loops retrieved 92% of graph networks. The [revised direction](experiments/06-composable-faculties/direction.md) puts learning the dynamics of computation first. |

Each phase links to individual experiment reports with the design, controls, results, limitations, and reproduction commands.

The project now separates four objectives: identifying computations, predicting how they evolve, executing them, and integrating them into another model. Progress on one has not implied progress on another.

The [reasoning corpus](experiments/process-reconstruction/corpus.md) combines CLRS trajectories with matched neural binding observations. The [process reconstruction pilot](experiments/process-reconstruction/) compiles standalone neural specialists and tests whether they preserve intermediate computations.

## Reproduce an experiment

Run the commands in each report from the repository root. The base environment runs the controlled CPU experiments and test suite. Reports that use pretrained models describe their separate dependencies and pinned assets.

```sh
uv venv --python 3.13
uv pip install -r requirements.txt
.venv/bin/python -m pytest -q
```

The [Stage 1 report](experiments/01-controlled-transfer/stage-01.md) is the starting point for a local experiment. Its default CPU run trains three associative recall architectures and writes the per-seed metrics under `runs/binding/`.

Source and command-line runners live in [atlas](atlas/), task generators in [reasoning_tasks](reasoning_tasks/), and configurations and asset locks in [configs](configs/). The repository includes aggregate metrics under `runs/`. Reports identify local artifacts such as raw prediction ledgers and checkpoints and explain how to regenerate them. The [environment snapshot](ENVIRONMENT.lock.txt) and [run checksum manifest](RUNS_MANIFEST.sha256) document the runs they cover.
