# Running the Compute-JEPA plan on a rented GPU machine

One script runs the whole plan on one Linux machine with a GPU (for example one
RTX 4090 and 32 or more CPU cores). It uses no keys, passwords or logins. Renting
the machine and signing in to the provider are yours to do.

## What it runs

- **Corpus:** every sequence of 1 to 4 of the 24 primitives, deduplicated by its
  outputs on all 16,807 inputs, the same held-out primitive pairs as the CPU
  runs, and 1,000 training programs by default (any number up to about 16,000
  with `--sizes`). Three trained implementations of every program, built on all
  CPU cores.
- **Learned methods, 3 seeds each, at every corpus size (35, 100, 300, 1,000):**
  - the fixed encoder over observations trained by JEPA (`obs-jepa`)
  - the same encoder trained by reconstruction (`obs-recon`)
  - the examples-only meta-learning rival (`io-recon`)
  - each at two sizes: width 144 (about 1M parameters) and width 320 (about 5M),
    for 20,000 steps (change with `--steps`, `--widths`)
- **Baselines:** the old first-round JEPA kept exactly as it was, and training
  from scratch on each unseen program's examples.
- **Tests:** accuracy on held-out compositions with 1 to 32 examples, on new
  implementations of training programs, the swap test, and the collapse check
  (spread across networks before and after the encoder's final normalisation).
- **Primitive experiment on the CPU cores at the same time:** whole programs,
  programs with intermediate traces, separate primitives, and scratch, 3 seeds,
  tested on unseen compositions at lengths 5, 8, 12 and 16 (trained on 4 to 6).

Several runs share the GPU at once (6 by default, `--gpu-jobs`).

## How to launch

1. Rent the machine and open a terminal on it. If the repository is private,
   sign in to GitHub there yourself first, or copy the repository over.
2. Set up:
   ```
   curl -fsSL https://raw.githubusercontent.com/rosharma719/new-ml-ideas/claude/project-thread-yda8uh/experiments/07-compute-jepa/cloud/setup.sh -o setup.sh
   bash setup.sh
   cd ~/new-ml-ideas
   ```
   (or, with the repository already on the machine, run
   `bash experiments/07-compute-jepa/cloud/setup.sh` from inside it.)
3. Get the time and cost estimate. Put in what the machine costs per hour:
   ```
   bash experiments/07-compute-jepa/cloud/launch.sh --price-per-hour 0.70
   ```
   This takes a few minutes, runs nothing else, and prints the projected hours
   and cost.
4. Start the full run inside `tmux` so it survives a dropped connection:
   ```
   tmux new -s cjepa
   bash experiments/07-compute-jepa/cloud/launch.sh --price-per-hour 0.70 --go
   ```
   Detach with Ctrl-b then d; come back with `tmux attach -t cjepa`.
5. If the machine stops or the run crashes, run the same `--go` command again.
   Finished runs are skipped and unfinished ones resume from their last
   checkpoint (every 1,000 steps). The corpus is built only once.

## Where the results go

Everything is under `runs/cloud/`:

- `summary.md`: the results tables (also printed at the end)
- `summary.json`, `results/*.json`: every run's full numbers
- `estimate.json`: the time and cost estimate
- `logs/`: one log per run; `launcher.log`: the launcher's own log
- `corpus/`: the corpus and its split
- `results/*.model.pt`: the trained models

To bring the results back, copy `runs/cloud/summary.md` and `runs/cloud/results/*.json`
to your laptop (for example with `scp`), or commit them to the branch.

## Useful options

| option | default | what it does |
|---|---|---|
| `--sizes` | `35,100,300,1000` | training-program counts; the largest sets the corpus size |
| `--widths` | `144,320` | model widths (about 1M and 5M parameters) |
| `--steps` | `20000` | training steps for every learned method, at every size |
| `--seeds` | `3` | seeds per method |
| `--methods` | `obs-recon,obs-jepa,io-recon` | add `obsw-recon` for the encoder that also reads the weights |
| `--gpu-jobs` | `6` | runs sharing the GPU at once; lower it if the GPU runs out of memory |
| `--prim-steps` | `30000` | training steps in the primitive experiment |
| `--skip-estimate` | off | with `--go`, start without the estimate |
| `--summary-only` | off | rebuild `summary.md` from what has finished |

A quick check that every stage works, on any machine (about 40 minutes on four
busy CPU cores):

```
python -m atlas.computejepa.cloud_run --work runs/smoke --sizes 35,60 --widths 32 \
  --steps 20 --dec-steps 20 --methods obs-recon,io-recon --seeds 1 --no-frozen \
  --prim-arms whole,scratch --prim-steps 20 --prim-width 32 --prim-lengths 5,8 --gpu-jobs 2 --cpu-jobs 1 --corpus-steps 50 \
  --corpus-workers 2 --corpus-chunk 40 --min-acc 0 --go --skip-estimate
```
