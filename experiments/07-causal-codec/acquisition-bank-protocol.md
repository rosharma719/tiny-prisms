# Offline census acquisition assay

Implemented in atlas/codec/acquisition_bank.py, reading the actual schema of atlas/codec/extract.py. This is a frozen-readout acquisition benchmark, not autonomous context execution or cross-algorithm fine-tuning.

```bash
python -m unittest atlas.codec.test_acquisition_bank
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m atlas.codec.acquisition_bank \
  runs/codec/evidence/*.npz --out runs/codec/acquisition-bank.json \
  --budgets 4 16 64 128 --widths 64 128 --matrices 2 4 8 --seeds 0 1 2
```

Start with one file, one width and one seed on a memory-constrained Mac. Each completed teacher is persisted atomically; output must be new. No raw bank data are checked into this commit.

## Controls and interpretation

All arms use the graph input summaries. All non-input arms get predicted-predecessor-chain features (valid reach, hop count, weighted length and chain length), avoiding mistaking readily decoded native predictions for hidden knowledge. The graph baseline is local input features, not an optimal graph algorithm or GNN. Ground-truth graph algorithms define the targets, not the fitted features. Hops and weighted distance include the extractor's -1 unreachable sentinel and report reachable-only MAE separately; reach reports balanced accuracy when both classes exist. lognsp is log(1 + number of shortest hop-paths), not necessarily weighted shortest-path multiplicity.

Final readout, early readouts, finite differences and controlled continuations use sorted incoming/outgoing pointer scores; early/FD/continuation arms compare final + k-1 selected matrices at matched retained matrix counts. This is not a true independent-transition dataset, and does not equalize teacher forward calls or extraction costs. Hidden trajectory features are compared using random projections with reported retained dimensions, plus a shuffled graph feature control. Projection caps dimension, not the cost of obtaining the raw teacher features; smaller raw feature blocks remain smaller. All feature extraction is available at inference on query graphs, so no claim of teacher-independent execution. Hidden features are pooled node summaries, not complete latent trajectories. Fixed clipping handles FP16 overflow but can distort large legitimate values; this is a first diagnostic, not a definitive best decoder. One file at a time; large banks are still decompressed into RAM.

Nested graph budgets, support-only grouped cross-validation, fold-local normalization and per-target ridge selection. No query targets used in fitting. Each teacher has separate native feature coordinates. The uncompressed ridge solver uses isotropic block scaling and is orthogonally equivariant in the tested numerical control, but the random projection and clipping need not preserve exact equivariance. A later full-bank rotation/permutation assay should use common transformed features/readouts, not independently random projection matrices. Report qualification and per-teacher curves; group by source checkpoint, not node observations as independent trials. Include raw feature and label counts; compute matching needs actual teacher query/forward counts. The code does not perform that matching. No independent-transition arrays exist in the extractor; collect those explicitly if needed.

## Executed local tests

Three unittest cases passed on a CPU-local copy of the implementation (NumPy 2.3.5): predecessor chains including a self-cycle; orthogonal rotation regression with full features; end-to-end synthetic NPZ with the extractor's shapes and negative-infinity logits, 22 rows with strict JSON serialization. Package import path adjusted for repo placement. The actual nine extracted census NPZ files are not available here, so no numerical acquisition results on actual teachers are claimed.

## Decision rule

Before more GPU pretraining, evaluate whether each modality improves marginal target-label efficiency beyond input/predecessor and final-readout baselines, including the shuffled control. Assess all targets separately, rather than aggregating different errors into a single score. Neither this readout assay nor the existing factorial by itself demonstrates reusable independent computation. The pending 573-recipient acquisition run tests a different mechanism: conventional adaptation. If neither supports an advantage, do not scale reconstruction as a proxy for acquisition.
