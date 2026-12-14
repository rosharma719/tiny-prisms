# Theta versus process reconstruction

Can a compact representation of observed computation preserve a teacher's reasoning better than a representation of its parameters? This pilot compares [Theta-200M](https://huggingface.co/weightspacelabs/theta-200M) and the [process compiler](README.md) on identical independently trained array-program MLPs. Both reconstruct the original MLP parameterization. The use of standard linear-layer tensors for Theta is an exact, reversible view of the existing teacher weights.

## Experimental setup

The held-out panel has four familiar-operation compositions, four compositions containing compare-exchange, and four pairs of output-equivalent programs with differing responses to a shared edit. All 16 teachers are trained separately. Each reconstruction receives the evidence assigned to its arm. The functional support consists of 12 demonstrations per teacher, with natural transitions and one edited transition per program step where applicable. The targets are the teacher's own predicted states. Evaluation uses 32 held-out input states per teacher and exact array, trace, continuation, and teacher-agreement scores. It also concatenates pairs of three-step specialists and scores six-step rollouts. The array width and individual program length are fixed.

| Arm | Evidence and update |
| --- | --- |
| Released Theta | Round-trip through the pinned Theta-200M encoder and decoder. |
| Theta, weight refinement | Adam on the encoded latent to reduce weight MSE with the original teacher. |
| Theta, functional refinement | Adam on the encoded latent using teacher outputs, traces and edits. |
| Theta, direct functional tuning | Adam on decoded weights with the same functional evidence and update count. |
| Process compiler | Separate pretrained process encoders receiving endpoints, traces, or traces with edits. |
| Distillation | Independently optimized per-program MLPs with the same functional evidence as full process reconstruction. |
| Matched-population controls | Compact weight and process autoencoders trained on the same 144 independent teachers. The weight autoencoder sees their weights. The process autoencoder sees their behavior. The compact weight latent is also evaluated after functional refinement. |

The full process compiler trains on symbolic programs in the original lab. The matched-population experiment uses MLP teacher predictions in pretraining for both learned methods' common source population. The released Theta checkpoint keeps its own original pretraining. All arms score the same evaluation teachers, support examples and query states. The runner records hashes of the packed teachers and observations to verify this across processes.

Refinement keeps model weights frozen when optimizing a latent. The frozen Theta decoder is called with gradients and checked against the released round-trip output on each teacher before updates. Each latent refinement arm retains the iterate with the best value on its own support objective. Distillation uses 180 updates. The comparison uses a single teacher panel and seed, so it reports descriptive accuracies for that panel.

## Results

| Reconstruction | Familiar composition | Withheld primitive | Both edited responses correct | Six-step familiar chain | Six-step chain with withheld primitive |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original teacher | 128/128 | 128/128 | 128/128 | 128/128 | 128/128 |
| Theta-200M | 128/128 | 128/128 | 128/128 | 128/128 | 128/128 |
| Theta, weight-latent refinement | 128/128 | 128/128 | 128/128 | 128/128 | 128/128 |
| Theta, functional-latent refinement | 128/128 | 128/128 | 128/128 | 128/128 | 128/128 |
| Theta, direct functional tuning | 128/128 | 127/128 | 128/128 | 128/128 | 127/128 |
| Process, endpoints | 1/128 | 4/128 | 0/128 | 12/128 | 2/128 |
| Process, ordinary traces | 125/128 | 52/128 | 0/128 | 121/128 | 19/128 |
| Process, traces and edits | 118/128 | 74/128 | 109/128 | 99/128 | 42/128 |
| Per-program causal distillation | 26/128 | 22/128 | 4/128 | 5/128 | 5/128 |

Unrefined Theta also reproduced all 512 natural teacher traces and all 512 edited continuations, including programs that used compare-exchange. The first exported teacher's round-trip weights changed by 13.7% in relative L2 norm while its outputs remained exact. The three updates of weight-latent or functional-latent refinement left both reconstructions at the behavioral ceiling. Direct tuning of decoded weights introduced one error on the withheld primitive panel.

All three reports have identical teacher, support, and program identifiers. The ordinary support traces matched within all four paired teacher cases. Theta had access to the full parameters and retained the original architecture. The functional arms had 12 demonstrations per teacher. This experiment establishes behavior preservation under those access conditions. Generalization to larger input structures and held-out target architectures calls for a different assay.

## Matched pretraining population

The compact weight encoder and decoder have 83,996 parameters. The process compiler has 91,937 parameters, including its executor. Both trained for 1,600 updates on the same 144 source teachers. The process compiler recovered 121/128 final arrays on familiar-operation compositions and both edited continuations on 64/128 paired trials. The compact weight autoencoder recovered 0/128 and 0/128, respectively, with or without functional latent refinement. The compact weight model is a fixed-layout, per-transition autoencoder. Its result applies to that design and training population.

## Reproduce

The Theta bridge uses the existing isolated environment and the pinned released model. A fresh environment can use the same source revision of the package.

```sh
uv venv --python 3.13 runs/emergence/theta-env
uv pip install --python runs/emergence/theta-env/bin/python -r requirements.txt \
  'wsl-theta @ git+https://github.com/weightspacelabs/theta.git@c9470aa79ac184383f16e84f5997c61d884c8668'
runs/emergence/theta-env/bin/python - <<'PY'
from theta import WeightSpacePipeline
from atlas.thetabridge.lape import THETA, THETA_REVISION

WeightSpacePipeline.from_pretrained(THETA, revision=THETA_REVISION)
PY

runs/emergence/theta-env/bin/python -m atlas.process.weight_comparison process
runs/emergence/theta-env/bin/python -m atlas.process.weight_comparison matched
runs/emergence/theta-env/bin/python -m atlas.process.weight_comparison theta \
  --theta-device mps --refine-steps 3 --export-dir runs/process/weight-comparison-artifacts/theta
```

Use `--theta-device cpu` on hosts without MPS. The model revision is `1ca50ef01360affdefa2f704371f9d51ba7291d8`. The 12 layer embeddings in `configs/theta_lape/process-mlp.safetensors` use the [validated LAPE pipeline](../../atlas/thetabridge/lape.py). The runner records three JSON reports under `runs/process/`.

## Education and inference

The benchmark export writes the first composition teacher and each reconstructed specialist as a versioned Safetensors file. A deployment host needs the array runtime and the artifact. The model, encoder, teacher, and support data belong to the acquisition job. The runtime returns both final outputs and the trajectory and accepts `--start` to resume from an intermediate state.

```sh
.venv/bin/python -m atlas.process.artifact \
  runs/process/weight-comparison-artifacts/theta/theta_function_refined.safetensors \
  --states '[[0,1,3,2],[4,2,0,1]]'
```

This deployment interface runs a standalone array specialist. Installation inside an LLM, fused Theta and process latents, and reconstruction of actual CLRS or ARC processors remain subsequent experiments.
