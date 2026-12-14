# Reasoning corpus

The first release has two exports. CLRS supplies symbolic algorithm trajectories. The existing binding specialists supply matched examples from independently trained PyTorch architectures. The exports use the same JSONL envelope and preserve each source's native representation.

| Export | Records | Evidence |
| --- | ---: | --- |
| CLRS and local selection sort | 512 | Original inputs, outputs and unpadded execution hints for seven CLRS algorithms and one local reference |
| Neural binding | 64 | Symbolic targets, transformer and Set-MLP readout activations and logits, matched interventions, and checkpoint references |

Each record includes a schema version, source, method, split, input hash, inputs, outputs, trace, interventions, and implementations. The input hash groups identical inputs across different methods. CLRS signals retain their locations and types. Binding records include actual edited inputs and expected outputs, plus observed neural intervention logits and expected targets. Checkpoint paths are relative to the export directory and include a SHA-256 digest.

## Qualified slices

The CLRS export sampled binary search, insertion sort, bubble sort, breadth-first search, depth-first search, Bellman–Ford, and longest common subsequence from the pinned release. Selection sort is a local reference run on the same keys as the two CLRS sorting methods. On all 64 shared inputs, the three methods agreed on the sorted values and produced distinct array trajectories, even after consecutive duplicate states were removed. The runner retains both the native hints and an array view decoded from CLRS predecessor chains. The laptop splits use problem sizes 8 and 16. [CLRS repository](https://github.com/google-deepmind/clrs) · [Pinned release](https://pypi.org/project/dm-clrs/2.0.3/)

The binding export reuses seed 0 from the existing associative-recall run. Each architecture matched all 64 symbolic answers. Each also matched the expected outcome on all 64 queried-value activation patches and all 64 corresponding distractor patches. The observation split is by sequence length. The weights come from the historical binding run.

## Reproduce

```sh
uv venv --python 3.12 runs/process/clrs-env
uv pip install --python runs/process/clrs-env/bin/python 'dm-clrs==2.0.3'
runs/process/clrs-env/bin/python -m atlas.process.corpus clrs \
  --out runs/process/corpus/clrs.jsonl

.venv/bin/python -m atlas.process.corpus binding \
  --out runs/process/corpus/binding.jsonl
```

The binding export expects the atlas checkpoint database and weights in `runs/binding`. [Stage 1](../01-controlled-transfer/stage-01.md) has the reproduction command. Use `--binding-run` to read another completed atlas run.

CLRS records currently carry symbolic hints and empty neural implementation and intervention fields. Binding contains a matched neural pair for one method. Corpus ingestion covers these two sources. LPN, Theta, RE-ARC, pyvene, and the frozen Qwen receiver remain subsequent integrations.
