# 07 · Compute-JEPA (cloud sandbox, CPU only)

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

## 5. Round two: a fixed encoder, an examples-only rival and a bigger corpus (`v2.py`, `corpus.py`)

All numbers below are per-token accuracy on unseen program families, mean over seeds with the range in brackets. K is how many inputs each unseen program was observed on. Chance is 14%. Results: `results/v2/`.

**Methods.**

- **Fixed encoder (`obs`):** one token per observation instead of one summary per neuron. Each neuron's activations are attended across the K observations, the neurons are pooled per observation, and a transformer runs across observations. `obsw` also passes messages along the network's real weights.
- **Examples only (`io`, the meta-learning rival):** the same model size, but it sees only the (input, output) pairs, never the network.
- Each encoder is trained by reconstruction (`recon`) or JEPA (`jepa`, with a variance term), then frozen; a separate decoder is trained on training programs only and used for every test.
- **Frozen old JEPA (`stat-jepa`):** the first-round model, unchanged, as a baseline.
- **Scratch:** a fresh network trained on the K examples of each unseen program.

**Input-only check.** Can the JEPA target be predicted from the query input alone, without the code? For the old JEPA the answer is mostly yes in a telling way: the predictor explains 97% of the target, the input alone only 9%, and yet its codes carry little about outputs, so the old target tracks which network it is rather than what it computes. The new JEPA target is not an input shortcut either (input alone 1 to 7%).

**35 programs from the toy world** (3 seeds, 2,500 steps):

| method | K=1 | K=4 | K=16 | K=32 | seen programs, new implementation, K=16 |
|---|---|---|---|---|---|
| examples only | 28 | 35 | 36 | 37 | 60 |
| fixed encoder, JEPA | 28 | 29 | 29 | 29 | 47 |
| fixed encoder, reconstruction | 29 | 34 | 35 | 35 | 60 |
| fixed encoder with weights, reconstruction | 33 | 35 | 36 | 36 | 63 |
| old JEPA (frozen) | 23 | 23 | 24 | 23 | 35 |
| scratch | 27 | 38 | 54 | 67 | — |

Seeds agree within 2 points. The fixed encoder now improves with more observations on programs it has seen (47% at K=1 to 61% at K=32), so the first-round flatness was the encoder. On unseen compositions it barely improves, and it does no better than examples alone.

**The corpus.** Every sequence of 1 to 4 of 24 primitives (43,272 sequences), run on all 16,807 inputs and deduplicated by exact outputs: 18,784 distinct non-constant functions. Six unordered primitive pairs are held out; a function is a test function if any sequence computing it uses a held-out pair, and no training program uses one. 30 test programs; nested training sets of 35, 100 and 300. Two implementations of each program for training, a third for the "new implementation" test. 709 of 725 networks compute their program exactly; the rest are skipped.

**Diversity sweep** (same model size, same 2,500 training steps, same test programs):

| method | programs | seeds | K=1 | K=4 | K=16 | K=32 | seen programs, new implementation, K=16 |
|---|---|---|---|---|---|---|---|
| examples only | 35 | 3 | 32 (31-32) | 36 | 36 | 38 (37-38) | 64 |
| | 100 | 3 | 39 | 43 | 44 | 45 | 48 |
| | 300 | 3 | 41 (41-42) | 46 | 47 | 47 | 44 |
| fixed encoder, reconstruction | 35 | 3 | 32 (32-32) | 37 | 38 | 38 (38-39) | 65 |
| | 100 | 1 | 39 | 44 | 46 | 47 | 49 |
| | 300 | 3 | 42 (42-43) | 46 | 47 | 48 (47-48) | 45 |
| fixed encoder, JEPA | 35 | 1 | 34 | 37 | 38 | 39 | 62 |
| | 100 | 1 | 39 | 41 | 42 | 42 | 46 |
| | 300 | 1 | 42 | 45 | 46 | 46 | 43 |
| scratch | (any) | 3 | 43 (42-45) | 50 | 62 | 71 | — |

- **More programs help, with diminishing returns:** about +9 points from 35 to 100 programs and +1 to +3 from 100 to 300, for every learned method.
- **Watching the network adds nothing over examples.** The fixed encoder and examples-only are within 1 to 2 points at every size; JEPA matches reconstruction on the corpus but not on the toy world.
- **Scratch is still best beyond one example.** The learned codes plateau around K=4 while scratch keeps climbing.
- **Longer training memorises, it doesn't generalise.** Examples-only at 35 programs: 2,500 steps 38%, 10,000 steps 35%, 40,000 steps 33% on unseen programs, while seen programs rise to 97%. At 300 programs: 47% at 2,500, 10,000 and 40,000 steps.

## 6. Round three: primitives or whole programs (`primitives_exp.py`, `results/prim/`)

A shared executor (a small transformer applied once per step, width 64) is given a learned code per step. After training, the executor is frozen and two codes are fitted to each unseen program from K examples (scratch fits the executor's weights too). Three arms, at the same number of training examples (8,000 steps of 64):

- **whole:** two-step programs, final outputs only
- **traced:** the same programs, also supervised on the intermediate state
- **prims:** single primitives only, never a composition

Test: 61 unseen two-step compositions (40 held-out primitive pairs, both orders), trained on lists of length 4 to 6, tested at 5, 8 and 12. 3 seeds.

| arm | K=4, length 5 | K=32, length 5 | K=32, length 12 | whole answer right, K=32, length 5 / 8 / 12 | training programs, K=16 |
|---|---|---|---|---|---|
| whole | 56 (54-58) | 88 (87-90) | 54 (52-55) | 75 / 32 / 15 | 83 |
| traced | 69 (67-71) | 83 (82-85) | 52 (50-55) | 71 / 33 / 15 | 78 |
| prims | 61 (59-63) | 76 (74-77) | 47 (47-48) | 59 / 29 / 15 | 74 |
| scratch | 38 (37-39) | 61 (58-64) | 40 (39-41) | 35 / 19 / 13 | — |

- **All three arms beat scratch clearly**, so a frozen executor plus fitted codes does transfer to unseen compositions, unlike the encoders in section 5.
- **Traces speed up learning but don't raise the ceiling:** traced is best with few examples (69 vs 56 at K=4) and slightly below whole at K=32.
- **Primitives alone get most of the way** (76 vs 88 at K=32) without ever seeing a composition.
- **Longer lists break every arm.** Whole answers right drop from 59-75% at length 5 to 15% at length 12, and scratch too, so none of these learned a length-general step.

## 7. Collapse check (`collapse.py`)

Following arXiv 2611.21596 (SADL), which shows a normalised projector can hide a collapsed encoder, we measured the code just before and just after the encoder's last normalisation. Ours is a LayerNorm (per example) rather than the paper's BatchNorm, so the mechanism may not apply. "Share of energy varying across networks" is variance across networks divided by the mean squared length (near 0 means every network gets nearly the same vector). "Signal" is variance across networks divided by the variance between two independent sets of observations of the same network. Held-out networks, K=16. Effective rank is out of 64.

| model | programs | accuracy, K=32 | share of energy varying across networks, before / after the norm | effective rank, before / after | signal, before / after |
|---|---|---|---|---|---|
| old JEPA (frozen) | 35 | 19 | 0.96 / 0.91 | 4.5 / 5.9 | 384 / 136 |
| fixed encoder, JEPA | 35 | 39 | 0.94 / 0.90 | 12.4 / 15.7 | 70 / 39 |
| fixed encoder, JEPA (step 2,000 of 2,500) | 300 | 46 | 0.84 / 0.79 | 16.5 / 18.0 | 32 / 25 |
| fixed encoder, reconstruction (step 2,000 of 2,500) | 300 | 48 | 0.79 / 0.77 | 22.4 / 23.4 | 18 / 16 |
| examples only | 35 | 37 | 0.62 / 0.65 | 13.8 / 14.5 | 23 / 20 |

For the JEPA targets, 86 to 94% of the energy varies across query inputs, the same before and after the norm. One seed each.

- **No hidden collapse.** Before the normalisation, 84 to 96% of every JEPA encoder's energy varies from network to network, against the 0.11% the SADL demonstration showed for a collapsed encoder. The normalisation changes these numbers only a little, so it is not hiding anything.
- **The old JEPA is narrow, not collapsed.** Its codes tell networks apart extremely well (signal 384) but use only about 5 of 64 directions, a third of the new encoders. That fits the input-only check in section 5: it learned which network it is looking at, in a few directions, and little about what the network computes.
- **So collapse does not explain the JEPA results here.** The bottleneck is what the code is about, not whether it survives. A SADL comparison is still cheap to add on the GPU, but these numbers predict little gain.

Every run from now on records this check (`collapse` in its results file).

## 8. Where this fell short

- **1,000 programs deferred**, as agreed; 35, 100 and 300 only.
- **Fewer seeds where they agreed.** Examples-only and scratch have 3 seeds at every size; the fixed encoder with reconstruction has 3 at 35 and 300 but 1 at 100; JEPA has 1 seed per size. Where 3 seeds exist they agree within about 1 point.
- **Short training and small models** (2,500 steps, about 200k parameters), set by the 4-core sandbox. Longer training was checked only for examples-only.
- **One split.** One set of held-out primitive pairs per experiment.
- **Still no real InterpBench or Tracr weights** (Hugging Face is not reachable from the sandbox).

## 9. Next

- **Rented GPU run:** `cloud/README.md` has a ready script for one GPU and many CPU cores: a 1,000 to 3,000 program corpus, the fixed encoder at about 1M and 5M parameters for 10,000 to 50,000 steps, every method above with 3 seeds, the primitive experiment with lists up to length 16, and an estimate of hours and cost before anything big runs.
- **Planned: learning the rule library from teachers.** Four arms, compared as learning curves (accuracy against examples and updates, several seeds), not one checkpoint: (1) outputs only, (2) ground-truth traces, (3) a teacher network's activations, aligned to the steps, (4) the same activations shuffled out of alignment, as a control. Teacher activations count as useful only if they beat ground-truth traces, since on synthetic tasks they are otherwise trace supervision under another name; the honest case for teachers is tasks with no ground-truth trace.

## Not done here

- Real InterpBench and Tracr weights: Hugging Face and Tracr's sources are not reachable from this sandbox, so nothing was trained or recorded on them.
- A decompiler baseline, transfer to a fresh recipient (Gate 4), and the compiled-versus-trained shortcut test (Gate 1).

## Reproduce

```sh
python3 -m atlas.computejepa.cpu_timing
python3 -m atlas.computejepa.splits
python3 -m atlas.computejepa.build_bank          # about 4 min per seed on 4 cores
python3 -m atlas.computejepa.jepa --steps 2000 --dec-steps 1500 --Q 4   # about 20 min
# round two and three
python3 -m atlas.computejepa.corpus --n-train 300                       # the corpus
python3 -m atlas.computejepa.v2 --world corpus --n-train 35 --method obs-recon --seed 0 \
  --steps 2500 --dec-steps 1000 --bs 16 --out runs/computejepa/v2/c35_obs-recon_s0.json   # about 20 min
python3 -m atlas.computejepa.primitives_exp --arm traced --seed 0 --steps 8000 --out runs/computejepa/prim/traced_s0.json
python3 -m atlas.computejepa.summarize c35; python3 -m atlas.computejepa.prim_summary
```

Methods for `v2`: `obs-recon`, `obs-jepa`, `obsw-recon`, `io-recon`, `stat-jepa`, `scratch`. On a rented GPU, use `cloud/README.md` instead.

Set `torch.set_flush_denormal(True)` on CPU; without it the network training ran several times slower.
