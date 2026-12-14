# 07 · Compute-JEPA, first pieces (cloud sandbox, CPU only)

Started on 2026-12-14 in a cloud sandbox with 4 CPU cores and no GPU, while the four-model capacity test runs on the Mac. This covers the parts of the sprint that fit here: an InterpBench inventory, grouped splits, a CPU timing, and a toy qualification run of an activation-only Compute-JEPA with the swap test. Nothing here touches `atlas/census` or `atlas/process`.

Code: `atlas/computejepa/`. Results: `results/`.

## 1. InterpBench inventory

See [interpbench-inventory.md](interpbench-inventory.md). The sandbox cannot download from Hugging Face, so 40 of the 86 cases were read from the public metadata page. `inventory_from_source.py` finishes the table on the Mac (untested against the real files).

- Every case ships **SIIT-trained weights only**. **Compiled Tracr weights are not shipped**; they have to be recompiled from the RASP source with Tracr.
- **24 of the 38 Tracr cases seen are one-token lookups** of about 520 parameters (width 4). Only 14 move information between positions, so InterpBench has little composition to learn from. This matters for Gate 3.
- The circuits preprint (arXiv 2608.08536) adds **8** TracrBench cases, not a separate "AdditionalTracrBench" set; it releases code but no separate data.

## 2. Splits

`splits.py` groups programs with a union-find before holding anything out: two programs share a group when they compute the same function on every input, or use the same pair of primitives in either order. Whole groups go to one side.

- **Toy world:** 8 primitives (4 value maps mod 7, reverse, rotate, running max, sort), ordered pairs of different primitives. 56 pairs reduce to **45 distinct functions in 26 groups** (for example "add 1 then reverse" equals "reverse then add 1"). Composition splits hold out 6 groups (10 programs) while every primitive still appears in training in both positions. Family splits hold out every program using one primitive. `check_split` asserts no held-out function or primitive pair appears in training.
- **InterpBench:** leave-one-family-out by description-level family, until the real RASP primitives are parsed. Composition splits for InterpBench need those primitives.

## 3. CPU timing (`cpu_timing.py`, `results/cpu_timing.json`)

Plain training to 100% validation accuracy on the "count smaller elements" task, Adam lr 1e-3, batch 512, 4 threads:

| shape | params | steps to 100% | time | ms per step | ms per SIIT-style step |
|---|---|---|---|---|---|
| case 63 (2 layers, width 24) | 15k | 2,600 | 43 s | 16 | 50 |
| case 21 (4 layers, width 50) | 123k | 600 | 27 s | 45 | 142 |

A SIIT-style step (behaviour + interchange + strictness passes) costs about 3× a plain step. How many steps SIIT needs to reach 100% interchange accuracy is not known without the circuit maps; InterpBench reports 1 to 8 GPU hours per model. If SIIT needs about 20k steps, one model takes 17 to 47 minutes here, and about 500 runs would take roughly 140 to 390 hours on this sandbox. Plain training of the small cases is cheap enough for the CPU; the SIIT runs are the part worth a GPU.

## 4. Toy Compute-JEPA qualification (`toyworld.py`, `jepa.py`, `results/toy_jepa.json`)

**Setup.** 45 toy programs × 3 seeds = 135 two-layer MLPs (96 units per layer), each trained on all 16,807 inputs; all 135 compute their program exactly. A network is observed only by running it on K inputs. Every neuron (192 hidden plus 35 output) becomes a token built from its activations on those inputs, so the encoder does not depend on unit order. A small transformer pools the tokens into 8 code tokens. Three methods share the encoder size (about 190k parameters):

- **JEPA:** predict, from the code and a new input, what a slowly updated copy of the encoder sees when the network runs on that input.
- **Reconstruction:** predict the network's output on the new input (sees output labels).
- **Contrastive:** match codes of the same network from different inputs.

After training, each encoder is frozen and a separate decoder is trained on training programs only, never on swapped codes. All tests use that decoder. Trained on seeds 0 and 1 of training programs; 2,000 steps each. Composition split seed 0. One training seed, so differences of a few points are noise.

**Accuracy per output token on unseen compositions** (chance 14%):

| K observations | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| from scratch (same MLP, trained on the K pairs) | 27% | 33% | 38% | 43% | 53% | 66% |
| JEPA | 22% | 22% | 22% | 23% | 23% | 22% |
| reconstruction | 33% | 32% | 32% | 34% | 33% | 33% |
| contrastive | 26% | 27% | 26% | 28% | 28% | 27% |

On seen programs run by an unseen seed: JEPA 35%, contrastive 43%, reconstruction 59% (K = 16).

**Swap test** (K = 16, counted only on tokens where the two programs differ):

| | own code → own answer | swapped code → donor's answer | swapped code → recipient's answer | half swap → donor / recipient | empty code → recipient |
|---|---|---|---|---|---|
| JEPA, unseen compositions | 23% | 23% | 17% | 22% / 20% | 19% |
| JEPA, seen programs | 34% | 33% | 19% | 26% / 26% | 20% |
| reconstruction, seen programs | 59% | 58% | 10% | 31% / 34% | 18% |
| contrastive, seen programs | 45% | 42% | 12% | 29% / 27% | 17% |

**What this shows.**

- **The test harness works.** For all three methods the decoder's answers follow the code: a swapped code moves answers to the donor's program, a half swap lands in between, and an empty code drops to near chance.
- **JEPA fails this first qualification.** Its codes carry the least about the computation, below both baselines, and do not improve with more observations. The likely cause is that its target is dominated by the input rather than by what the network does with it.
- **No learned code beats training from scratch on unseen compositions beyond 1 observation.** All three encoders are flat in K, so the encoder is not combining observations; the neuron-token pooling (an activation-weighted mean of inputs) is the first suspect. Reconstruction's training loss was still high (1.0) at 2,000 steps, so the encoders are also undertrained.

**Next, in order:** (1) fix the encoder so accuracy rises with K on seen programs (richer per-neuron features, more steps) before comparing methods; (2) make the JEPA target depend on the network, for example by predicting the target from the code of other inputs rather than a single input, and check it against reconstruction; (3) rerun with 3 split seeds and the family splits. Gate 0 should pass on seen programs before any Gate 3 claim.

## Not done here

- Real InterpBench and Tracr weights: Hugging Face and Tracr's sources are not reachable from this sandbox, so nothing was trained or recorded on them.
- Meta-learning and decompiler baselines, transfer to a fresh recipient (Gate 4), and the compiled-versus-trained shortcut test (Gate 1).

## Reproduce

```sh
python3 -m atlas.computejepa.cpu_timing
python3 -m atlas.computejepa.splits
python3 -m atlas.computejepa.build_bank          # about 4 min per seed on 4 cores
python3 -m atlas.computejepa.jepa --steps 2000 --dec-steps 1500 --Q 4   # about 20 min
```

Set `torch.set_flush_denormal(True)` on CPU; without it the network training ran several times slower.
