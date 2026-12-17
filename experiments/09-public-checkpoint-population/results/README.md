# Public-checkpoint pilot results (2026-12-16, Mac CPU)

All runs: Pythia-14m family, TinyStories validation text (train docs 0–199; test docs 200–399, disjoint).
Banks (201 MB) stay off-repo in `runs/public/banks/`.

- `block-oracle-l0.json`, `pythia14m-varpro.json`: capacity probe v1/v2 (layers 0/2/4, rev cf967c0). INT4 RTN beats
  varpro rank 128 on grafted NLL on every layer at ~1/3 the bytes; NMSE does not predict graft loss.
- `factorized-l2.json`: factorized INT8 graft, layer 2, 64 support docs. Rank 128 MSE matches INT4 NMSE at half the
  bytes but held-out KL .350 vs INT4 .192; KL/hybrid training worsens held-out KL (likely overfitting); QAT = RTN.
- `manifest.json`: 8 train lineages (pythia-14m, seed1–7) and 3 test lineages (seed8, seed9, deduped), layers 0/2/4.
  seed1–9 are pinned to the SFconvertbot safetensors conversion on `refs/pr/1` (`seed-revs.txt`); seed8's conversion
  was checked bit-identical to its original pickle (94/94 tensors).
- `population-kernel.json`: 487-parameter population prior vs tuned generic kernel on 9 held-out blocks.
  Mean NMSE at 4/16/64/128 observations: population .864/.572/.243/.157, generic .867/.579/.244/.159,
  untrained .884/.610/.278/.185, shuffled .972/.821/.688/.581. ~1% gain; per-block effects range −16% to +41%.
  Fails the proposed 10% acquisition gate.
