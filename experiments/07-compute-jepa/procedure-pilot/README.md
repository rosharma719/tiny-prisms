# Procedure pilot and modular-execution reproduction

Run from this directory with PyTorch, NumPy, scikit-learn and SciPy:
```sh
python base.py --steps 600
python teachers.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python events.py
```
The first command reproduces the five-way modular-execution screen; it is optional for event clustering. The next two regenerate trained teachers and the leave-one-teacher-out clustering results. Checkpoints are generated locally and not committed. The CSV/JSON reported here contains rounded fold-level results, not a binary checkpoint archive.

## Previous modular screen (three seeds, 600 updates, exact %)
| Arm | Unseen pairs | Depth 3 | Depth 4 | 12 objects |
|---|---:|---:|---:|---:|
| Monolithic | 2.0 | .9 | 2.0 | .5 |
| Shared, outputs only | 38.3 | 30.8 | 26.0 | 16.5 |
| Shared, traces | 48.8 | 40.4 | 34.4 | 28.3 |
| Shared, separated transitions | 73.5 | 64.5 | 62.0 | 36.3 |
| Low-rank library | 82.7 | 76.1 | 73.3 | 41.2 |

At 1800 updates (one seed), the output-only shared executor reached 100% unseen pair/depth-four accuracy and 99.6% for size 12. Trace/primitive supervision accelerates optimization; no asymptotic advantage established. Rule IDs and boundaries are supplied. Anonymous rule-reuse and GPU checkpoint runner from previous package not included in this commit.

## Current event pilot
Final teacher exact on held-out pairs: 1.000, 1.000, .990234 for seeds 11,22,33. Depth-four exact .998047, 1.000, .980469. Size 12 .988281, .994141, .953125. Teacher checkpoint selection used held-out composition performance; this is exploratory, not a blind held-out generalization claim.

Each event executes one step on random input, with six additional one-position +1 mod 7 edits. Compare signed categorical or soft-output differences, position-wise dependency maps from those same outputs, and hidden-state delta norms. All views also receive the base input/output. Feature blocks are train-centered and normalized by overall RMS times sqrt dimensionality. Fit eight-cluster KMeans on two teachers (3072 events), predict third (1536); mapping by Hungarian uses training labels only. Rotation of hidden basis leaves norms unchanged, not general basis invariance. Hidden labels are not used for fitting clusters, but rule-conditioned teachers, object positions and boundaries are supplied. No interventions directly on hidden units; these are input edits with hidden response measurements.

A strong structured answer-only baseline beats the hidden view. This suggests comparing multimodal predictors against matched structured behavioral evidence, rather than treating raw outputs as the sole behavioral baseline. No unique procedure-discovery advantage established. See ../sadl.md for the next experiment.
