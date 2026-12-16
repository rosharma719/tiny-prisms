# Pythia first gate: solver revision, 2026-12-16

Researcher-reported original real-checkpoint run (raw JSON not accessible here): EleutherAI/pythia-14m revision beginning cf967c0, layer 0 MLP, 4081 support tokens in 64 TinyStories documents, 2048 query tokens in 32 documents. Metric is uncentered normalized squared error, not conventional centered unexplained variance.

| Method | NMSE | Stored scalar words |
|---|---:|---:|
| Linear | .133 | 16513 |
| Fixed rank 8 / 32 / 64 | .129 / .124 / .119 | 17500 / 20600 / 24700 approx |
| Adaptive rank 8 / 32 / 64 | .162 / .142 / .139 | 18600 / 24700 / 33000 approx |
| Native | 0 | 131712 |

The first adaptive implementation worsened held-out error, so the result cannot establish a capacity limit. No downstream replacement/perplexity results yet; .119 NMSE alone does not establish failure to integrate. One layer/model/corpus only; no population training.

## V2: variable projection and mandatory competitors

Separate block_gate_v2.py preserves original benchmark. The readout is solved exactly by full-batch ridge at every feature-update iteration. Optimize nonlinear feature weights only; the detached closed-form optimum gives the envelope gradient of the regularized training objective. Tune ridge on support validation documents, retain best support-validation snapshot including step zero, then refit readout on all support. This guarantees validation selection no worse than starting snapshot, not query improvement. The validation split reduces the training subset; random features use a CPU seed per rank, so original V1 and V2 fixed features differ. Query never selects a snapshot or rank. Feature rank still constrains capacity; dense linear skip/readout is large and may not compress well. The solver uses FP32 normal equations and full-batch updates; conditioning and compute need real-model measurement.

Native RTN4/8 are symmetric per-stored-matrix-row quantization with fp32 scales and bias; estimated packed bytes, evaluated with dequantized native weights, not GPTQ or packed kernel performance. Fixed context marginal words omit regenerable seed-defined features; serialized tensor words include them. All adaptive context tensors charged, but no serialization/metadata/runtime overhead charged. Both native and context storage estimates exclude common model infrastructure. Optional graft replaces the MLP module itself, not merely overrides its output after native execution. Evaluate native NLL and one validation-selected rank per arm plus quantized natives; no query selection. Only one layer replaced at a time; no generation rollout/multi-layer replacement, no throughput claims. Upstream hidden inputs are teacher-generated for standalone capacity evaluation. Pretrained model only used for extraction and scoring, not a shared population prior.

```bash
# Run from repository root; reuse the same pinned full revision and JSONL file.
python experiments/09-public-checkpoint-population/block_gate_v2.py \
 --model EleutherAI/pythia-14m --revision "$REV" --docs "$DOCS" \
 --layers 0 2 4 --ranks 8 32 64 128 --steps 100 --device cpu --graft \
 --out runs/public/pythia14m-varpro.json
```

Choose valid layer indices for the actual model config. Context checkpoints saved per layer, results atomically updated after each layer. Start with 0 if uncertain. No new GPU rental needed. Later compare separate corpus and model lineages, then acquisition-specific training if capacity/storage tradeoff warrants it.

Local CPU checks actually executed on V2 implementation (PyTorch 2.10): synthetic 8D nonlinear target, 256 support grouped into 16 documents, 64 query, 40 updates. Linear .256126; fixed/varpro rank4 .253849/.253420; rank8 .253812/.250813. Validation snapshot retention verified, all saved context predictions finite. RTN4/8 estimated byte counts 320/448 on test MLP. Toy language model identity replacement preserves NLL; alternate replacement bypasses native block and restores module after scoring; activation collection shape checked. First hook-based identity smoke test recursed because replacement was the same module; corrected to actual module substitution and re-ran successfully. The provided unittest file records equivalent checks; it was not independently invoked from GitHub. Real Pythia, transformers loading, CUDA and actual graft loss remain untested here. This is a new file so existing Mac/pod jobs are not overwritten.
