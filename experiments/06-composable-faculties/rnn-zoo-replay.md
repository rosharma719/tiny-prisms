# Formal-language RNN checkpoint replay

The [released RNN zoo](https://zenodo.org/records/10835106) supplies a recurrent source population alongside the CLRS census. A range reader retrieved the final stored checkpoint of each of the first 24 independent runs from `formal_languages_tokens_4_length_42_2x32`. Each chosen row was stored at step 20,000. The archive contains nine checkpoints per run, so earlier snapshots were excluded from the teacher count.

## Replay and valid views

The local PyTorch LSTM reproduced 97,188 of 98,400 released argmax decisions (98.77%). The largest per-teacher mean absolute log-probability discrepancy was 0.09388. The replay therefore needs investigation before these checkpoints can be used as exact references for a weight-space comparison.

Within the reconstructed networks, we permuted the gates, recurrent connections, next-layer input columns and readout together. The maximum log-probability change across the 24 teachers was 0.0000172 on natural continuations and 0.0000362 after swapping recurrent states between examples at the sequence midpoint. The swap changed the unpermuted model's argmax at 13,578 positions. This supplies a verified coordinate nuisance for the local networks, including in active counterfactual continuations. Independently trained networks were never treated as equivalent views merely because they share an architecture.

```bash
uv run --no-project --with numpy --with remotezip python -m atlas.process.rnn_zoo fetch
python -m atlas.process.rnn_zoo audit
```

The archive reader and metadata preserve the chosen checkpoint rows. The retrieved slice had SHA-256 `4fbdd21b5a63c1c49a2858cbe61546424d26948d43b6ef7fefb0c33a27706e71`.
