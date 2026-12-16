# Real-data bridge: checkpoint populations and predictive views

## Executed CPU control
Scikit-learn load_digits (real 8x8 handwritten images); five independent splits and two independently trained classifiers per split: tanh MLP and CNN, both 32-dimensional penultimate features. 900 classifier-train, 300 paired unlabeled calibration, 200 source auxiliary labels, 64 nested target support, 333 query. Train 35 epochs, 15 minibatches per epoch. Test accuracy .937–.979. Four standardized auxiliary targets: ink, horizontal/vertical center of mass, left-right asymmetry, not explicit digit-class supervision. Both directions MLP→CNN and CNN→MLP; ridge align paired unlabeled features, transfer source readout, fit target residual with support-only LOO ridge. Shuffled calibration control, raw pixels/logits target-only controls, target 200-label reference. All methods share query split; source and target classifier training images shared. Results in real_views_summary.json, regenerate per-run rows using python real_views.py. Executed with CPU PyTorch, NumPy, sklearn. No public checkpoints were downloaded (network DNS failed); this is a real-data, different-architecture positive control, not external checkpoint evaluation. The transferred prior has 200 source labels and 300 paired examples, so this is not matched total evidence or zero-shot operator acquisition. Source/target label reference has access to the same 200 labels. No autonomous execution or causal claim. At 16 target labels matched prior/refit .576 vs target-only .811, shuffled .855, pixels .743; at 64 pixels .260 beats transferred .450. No-refit .543 outperforms refinement at 4/8/16. This suggests support-only shrinkage may still overfit and a raw-feature fallback matters.

## Public checkpoint protocol (proposed; not executed)

Theta: https://weightspacelabs.ai/theta/ and https://arxiv.org/abs/2612.25075 report 50,000 selected HF models, 170B weight tokens, weight reconstruction pretraining. Our goal is functional and causal evidence, not matching scale. Related https://arxiv.org/abs/2510.02096 uses public model hubs.

Training candidates:
- Pythia small models https://github.com/EleutherAI/pythia ; https://huggingface.co/EleutherAI/pythia-14m ; https://huggingface.co/EleutherAI/pythia-31m ; use checkpoints from multiple lineages where available, hold out complete runs. Revisions of a single training trajectory are not independent teachers.
- https://huggingface.co/roneneldan/TinyStories-1M and sibling 3M/8M/28M/33M models; verify actual parameter counts, licenses, safe loading, lineage and tokenizer. Probe on fixed public texts from https://huggingface.co/datasets/roneneldan/TinyStories and https://huggingface.co/datasets/Salesforce/wikitext ; dataset source and exact revision recorded; reserve documents, not overlapping windows.
- https://github.com/ModelZoos/ModelZooDataset for checkpoint populations with recorded task and training-run metadata.
- Existing census and InterpBench for causal and reasoning-specific targets; retain separate locked algorithm families.

External evaluation (do not use in training):
- https://huggingface.co/datasets/weightspacelabs/eval-zoo-gpt2-lm1b (10 runs, GPT2 6 layers, width128)
- https://huggingface.co/datasets/weightspacelabs/eval-zoo-resnet18-cifar10
- https://huggingface.co/datasets/weightspacelabs/eval-zoo-resnet18-cifar100
- https://huggingface.co/datasets/weightspacelabs/eval-zoo-vit-cifar10
- Theta 200M https://huggingface.co/weightspacelabs/theta-200M ; its weights-only objective is not identical, report native weight reconstruction and functional evaluation separately.

### Manifest and evidence
Pin repository/revision, hashes, license, lineage, architecture, tokenizer/dataset ID, parameter count, quality and exact probe splits. Reject random or failed checkpoints from qualified panel; retain as labeled negatives. Avoid untrusted pickle and remote code by default; quarantine incompatible models. Do not assume all candidates have safetensors. Avoid training on released evaluation zoos; check lineage overlap against training data where possible. Same textual event via character/byte span rather than token index across incompatible tokenizers. Use matching natural inputs, layerwise residual/attention/MLP streams, next-token distributions on shared vocabulary only or text continuation scoring, Jacobian-vector products and on-manifold patch responses. Preserve full native interfaces in locked eval; charge them if used by recipient. Temporal correspondence between model depth and recurrent time is not assumed; learn predictive correspondence and test shuffled/wrong-teacher controls. Keep input-specific evidence on disk with per-document split and model lineage identifiers. Start 8–16 teachers, 128 support and 128 held-out input events per teacher, 32 continuation queries, 2 intervention directions; measure actual memory/throughput before enlarging. Prefer reusable traces over repeatedly running teachers. Storage example: 16 teachers ×256 events ×8 selected layers ×128 hidden ×2 bytes ≈8 MiB for one state/event/layer (excludes multiple token positions, logits, weights, edits and metadata); 32 token positions would be 256 MiB. Teacher models resident one at a time.

### Gates
1. First qualify abundant-data context oracle on actual blocks with native input/output shapes, including attention and residual pathways; compare native quantization and standalone student. Block evaluation is not full-network reconstruction.
2. Matched same-document views vs shuffled / wrong-checkpoint / same-model augmentation; compare simple ridge/CCA and generic system identification before learned alignment. Never call embedding similarity alone transfer.
3. Freeze a context and evaluate independent execution on disjoint documents; measure next-state, multi-layer rollout, native task performance and held-out causal responses. Report bytes including adapters/shared weights and actual acquisition compute.
4. Population accumulation with nested independent lineages, fixed total observations and matched compute. Compare scratch, conventional transfer, native compression and context inference. Separate unseen checkpoint, unseen lineage, unseen architecture, unseen mechanism. Only scale if oracle and acquisition gates pass.

No GPU queue edits, no public model download or new pretrained foundation model claimed in this commit.


## Source-label-matched controls (subsequent CPU run)

Re-executed original script and reproduced every reported aggregate exactly. Added real_views_source_matched.py and real_views_source_matched_summary.json. Same split, networks, task, calibration and seeds; no additional classifier training beyond reproducing the original run. Pool 200 source auxiliary labels with the nested target support for direct pixel and target-feature ridge, or use a pixel prior followed by target refinement. Direct pixel methods do not need the 300 paired unlabeled calibration observations.

| Target labels | Aligned transfer | Pooled target features | Pooled pixels | Pixels source-only |
|---:|---:|---:|---:|---:|
| 4 | .546517 | .397701 | .144673 | .146090 |
| 8 | .741845 | .397405 | .143361 | .146090 |
| 16 | .576173 | .397343 | .139458 | .146090 |
| 32 | .513190 | .397041 | .137190 | .146090 |
| 64 | .450207 | .394566 | .131897 | .146090 |

The earlier aligned-transfer result survives shuffled-correspondence controls, but fails against straightforward use of the same source task labels. This is evidence of transferable readouts, not evidence of superior acquisition or an effective population prior. These targets are directly accessible image statistics; the result is not a universal negative for abstract computational alignment. Keep matched source-label pooling and direct-input baselines in future experiments. No causal or rollout experiment is implied.
