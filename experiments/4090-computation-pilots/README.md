# 4090 computation pilots

This branch builds on research/prh-stitching (four independently trained MLP,
GRU, transformer and GNN architectures; direct, rollout, JEPA and contrastive
objectives). It adds a variable-size graph substrate and a stricter test:
each operator network is trained on only half the operations, so execution
must alternate between networks with complementary capabilities.

## 0. Environment / smoke

Use an existing CUDA PyTorch installation in the repository environment.
No external checkpoints or dataset downloads are required by these pilots.
The new graph runner was not executed in the authoring environment; run this
small smoke first. A two-update run checks plumbing, not learning.

```sh
python -c 'import torch; print(torch.__version__, torch.cuda.is_available()); assert torch.cuda.is_available()'
python -m atlas.stitch.graph_prh --device cuda --out runs/graph-prh-smoke \
  --steps 2 --batch 8 --width 16 --n 8 --degree 2 --test 4 \
  --align 2 --lengths 1 2 --sequences 1 --seeds 0
```

For a CPU-only smoke use --device cpu and a separate output directory.

## 1. Complementary graph operators (first GPU job)

```sh
python -m atlas.stitch.graph_prh --device cuda --out runs/graph-prh-4090 \
  --steps 12000 --batch 128 --width 64 --seeds 0 \
  --objectives direct rollout jepa --reuse
```

The independently trained GNN and masked-attention model implement two
operations each. The graph is a directed random graph with self edges.
Operations are incoming-neighbor max, sum modulo 8, min, and a modular
difference. Training is on 16-node graphs; evaluation includes 32- and
64-node graphs and a shifted degree distribution.

Each model has its own graph-context encoder, operation-conditioned latent
transition and decoder. JEPA uses an EMA target encoder and a
variance/covariance regularizer; the readout gets detached encoder latents
only. Direct and rollout prediction are supervised controls. The comparison
uses equal update counts but not equal FLOPs; record wall times and profile
before claiming compute efficiency. Operation labels and node correspondence
are supplied. This is a controlled substrate test, not unsupervised
computational discovery or an external CLRS benchmark.

Each JSON reports per-operation native accuracy, exact whole-graph and node
accuracy on alternating compositions, and results on cases that distinguish
correct vs wrong recipient operations. A shared node-wise ridge bridge is
fitted on 4/16/64 fresh graph-state pairs (not transition outputs).
Controls: identity, shuffled correspondence, wrong operation,
decode/re-encode, and gold-state re-encoding at handoffs (oracle).
The oracle isolates native transition/readout limits but is not deployable.
Saved checkpoints contain weights, training logs and configuration.

**Gate before scaling:** require at least 95% per-operation node accuracy on
in-distribution graphs in each architecture; report exact graph accuracy
rather than replacing it with node accuracy. Compare native performance and
oracle handoffs before interpreting bridge failures. On lengths 4/8, examine
wrong-op-sensitive exact accuracy with adequate sample counts. Do not declare
a JEPA advantage merely because its bridge fits better. Compare against
decode/re-encode, and require consistency across seeds and assignments.
If modular arithmetic is not learned natively, diagnose that operation first
rather than attributing its failure to latent interoperability.

If native models qualify, run seeds 1/2 and reverse operation assignments:

```sh
python -m atlas.stitch.graph_prh --device cuda --out runs/graph-prh-4090 \
  --steps 12000 --batch 128 --width 64 --seeds 1 2 --reuse
python -m atlas.stitch.graph_prh --device cuda --out runs/graph-prh-4090 \
  --steps 12000 --batch 128 --width 64 --seeds 0 1 2 --swap --reuse
```

The --full-ops flag is a same-capability control; both networks then know
all four operations. --reuse loads only matching completed checkpoints,
not interrupted optimizer states. Lower --batch if VRAM is insufficient.
Use a new output directory when changing training hyperparameters.

## 2. Cross-architecture PRH reproduction

The inherited runner is at atlas/stitch/prh.py. Start with MLP and
transformer, then add GRU and GNN; use the same training seed numbers
but independently initialized architectures. Start with one seed before
expanding. Evaluation is quadratic in the number of checkpoints.

```sh
set -e
D=runs/prh-4090
mkdir -p "$D"
for arch in mlp transformer; do
  for objective in jepa rollout direct; do
    python -m atlas.stitch.prh train --arch "$arch" --objective "$objective" \
      --seed 0 --ops main --steps 12000 --batch 256 --out "$D"
  done
done
for arch in mlp transformer; do
  python -m atlas.stitch.prh train --arch "$arch" --objective jepa \
    --seed 0 --ops unrelated --steps 12000 --batch 256 --out "$D"
done
python -m atlas.stitch.prh evaluate --models "$D" --out "$D/evaluation.json" \
  --ns 0 16 64 256 --mlp-ns 64 --lengths 1 2 4 8 16 --test 256 --sequences 4
```

The existing unrelated-operation and random-network relay controls test
whether a bridge merely passes information through a network. They do not
replace the complementary execution and shuffled correspondence controls.

## Decision

Only if native qualification and operational interoperability survive these
controls should we invest in an amortized multi-network computation encoder.
A future encoder must predict withheld intervention responses and enable
execution on held-out network/algorithm families; the current branch does
not implement that full foundation model or make claims about CLRS transfer.
Keep raw metrics and failed runs. No training results are asserted here.
