# 08 · Positive controls: ContextRNN few-shot and NPS rule discovery

Two published results that the Compute-JEPA plan leans on, rerun in the cloud
sandbox (4 CPUs, no GPU) with the authors' own code, 3 seeds each, before we
build on them.

| | ContextRNN (Shan, Minni & Duncker, NeurIPS 2025) | Neural Production Systems (Goyal, Didolkar et al., NeurIPS 2021) |
|---|---|---|
| Code | github.com/dunckerlab/contextrnn @ `4f8abe75` | github.com/anirudh9119/neural_production_systems @ `9fef8f35` |
| Claim checked | Frozen executor + new task model learns MemoryAnti in ~40 trials (83%); baselines 53–64% after 512 | Rules separate by operation without operation-to-rule labels; low error that grows slowly with sequence length |
| Verdict | **Reproduces qualitatively, lower numbers.** Fastest learner by a wide margin at every budget up to 40 trials; 64% (not 83%) at 40 | **Reproduces.** Clean one-rule-per-operation split in 3/3 seeds; 2.5–5.5x lower error than the baseline at lengths 20–50 |

Neither repo has a license file, so their code is not copied here. `setup.sh`
clones both at the commits above; our scripts import them unmodified.

## 1. ContextRNN: frozen-executor few-shot learning

### Setup

Pretrain sequentially on M'Pro, M'Anti and MemoryPro (1000 batches of 256 per
task), then give each method MemoryAnti trials one at a time (batch size 1).
All methods see **the same trials in the same order**, and are scored after
0, 4, 8, 16, 20, 32, 40, 64, 128, 256 and 512 trials on the same 200 fresh
MemoryAnti test trials (strict criterion: fixation held and response angle
within π/10 throughout the response).

| Method | What learns on MemoryAnti |
|---|---|
| ContextRNN | Only the task model ("what" system). Executor RNN frozen. |
| Hypernetwork | Whole model, new task embedding, continual-learning regulariser |
| OWP | Whole leaky RNN, updates projected away from old tasks' activity |
| Adam fine-tune | Whole leaky RNN pretrained with plain Adam (added; not in the paper) |
| Adam from scratch | Fresh leaky RNN (this is what the paper's "Adam" curve is, per its plotting code) |

The authors released code but **no configs or trained models**. Settings come
from the paper's appendix where it states them: 256 units, α 0.1, recurrent
noise 0.05, ReLU, rank 3 per context, ContextRNN learning rate 0.001 halved
after each task with L2 1e-5 on used contexts, baselines lr 0.01 and L2 1e-5,
off-response loss weight 0.2, 8 stimulus angles, hypernetwork sizes and
regularisers from Appendix E. Guessed or code defaults: input noise 0.05,
OWP's λ (0.001), fixation coding, no grace period. `contextrnn/repro.py` lists
every value and its source.

Two deviations were forced:
- **Epoch vocabulary.** The paper mentions 10 shared epochs, which matches the
  code's `epoch_type=2` (separate fixation and delay epochs). The released task
  model crashes on it, because those two epochs are identical observations.
  We use `epoch_type=1`, where fixation and delay are one context.
- **Speed.** Without `opt_einsum` installed, the executor's 4-way einsum builds
  a batch × hidden × hidden × rank tensor every time step (~20x slower).
  Installing it changes nothing numerically.

### Results (3 seeds; mean, with [min–max])

MemoryAnti accuracy after N training trials:

| Method | 8 | 20 | 40 | 128 | 512 |
|---|---|---|---|---|---|
| **ContextRNN** (executor frozen) | 0.15 [0.09–0.17] | **0.43** [0.38–0.47] | **0.64** [0.56–0.73] | **0.65** [0.56–0.75] | **0.65** [0.55–0.76] |
| Hypernetwork | 0.05 [0.00–0.16] | 0.14 [0.03–0.35] | 0.23 [0.07–0.50] | 0.62 [0.56–0.69] | 0.54 [0.38–0.70] |
| OWP | 0.00 | 0.00 | 0.00 | 0.11 [0.05–0.22] | 0.48 [0.29–0.65] |
| Adam fine-tune | 0.07 [0.04–0.10] | 0.15 [0.12–0.20] | 0.21 [0.12–0.31] | 0.17 [0.11–0.22] | 0.48 [0.40–0.55] |
| Adam from scratch | 0.00 | 0.00 | 0.00 | 0.00 | 0.16 [0.05–0.25] |
| *Paper* | | | *ContextRNN 0.83* | | *Hyper 0.64, Adam 0.56, OWP 0.53* |

Accuracy on the three pretraining tasks (mean) stays at 0.91–0.92 for
ContextRNN throughout, 0.95–0.96 for OWP, drops to 0.35–0.8 for the
hypernetwork while it learns, and collapses to under 0.1 for Adam fine-tuning.

Per seed, ContextRNN at 40 / 512 trials: 0.73 / 0.77, 0.57 / 0.55, 0.63 / 0.65.

**Ceiling of the frozen executor.** Feeding the executor the true epoch labels
for MemoryAnti (no inference) gives 0.81, 0.60 and 0.62 for the three seeds.
ContextRNN's task model reaches within 2–5 points of that by 40 trials. So the
"what" system does its job almost perfectly; what limits accuracy is how well
the frozen executor's pieces compose into MemoryAnti. The seed spread follows
the executor too (seed 0's executor learned M'Anti to only about 0.75 vs 0.94 for
seed 1, yet composes MemoryAnti better).

### What this means

- **The qualitative claim holds.** Recombining frozen components via a new
  context program is far more sample-efficient than any weight-updating
  baseline at matched budgets: at 40 trials ContextRNN is at 0.64 while the
  best baseline is at 0.23, and nothing else reaches ContextRNN's level until
  ~128 trials, where the hypernetwork catches up. It also forgets nothing, since the executor is frozen.
- **The paper's headline numbers don't reproduce exactly.** 0.64 vs 0.83 at 40
  trials, and the baselines at 512 trials land at 0.48–0.54 (the paper's 0.53–0.64)
  except Adam from scratch at 0.16 vs 0.56. With reconstructed settings, I
  can't separate "different hyperparameters" from "the paper's numbers are
  optimistic". The oracle-context ceiling points to the executor, not the
  inference, as where the gap sits.
- **The paper's comparison was not matched-budget, and matching it doesn't
  change the winner.** At 512 trials the hypernetwork (0.54) is within seed
  noise of ContextRNN (0.65); the advantage is speed, not final accuracy.
- **Compute is not matched.** ContextRNN does 10 EM iterations per trial in its
  task model; baselines do one gradient step per trial. Counting trials is the
  right axis for "education", but worth stating.

## 2. Neural Production Systems: arithmetic rule discovery

### Setup

The repo's numerical arithmetic task: each sequence is 20 steps; at each step
the model gets the previous running total, a new number in [0, 1] and a
one-hot for the operation (+, −, ×), and predicts the new total. Training is
teacher-forced; evaluation feeds back the model's own predictions. NPS has 3
rules and picks one per step with hard (Gumbel) attention. Settings are the
README's (`runner.sh 3 32 64 <seed>`): 99 epochs, lr 1e-4, batch 50. Seeds 1–3.

Baseline: the same script with `num_rules 0`, an MLP on (previous total, number,
operation one-hot). NPS builds 2.1M parameters but only ~69K receive gradient on
this task, versus 21.7K for the baseline, so I also ran the baseline at
`nhid 352` (~70K parameters) as a capacity check.

Important for how we use this: **the operation is an input.** What NPS
"discovers" without labels is which rule slot handles which operation, i.e.
unsupervised routing of a given signal to reusable modules. It is not
inferring the operation from data.

### Results (3 seeds)

Rule segregation (share of steps whose rule matches its operation's majority rule):

| Seed | At best checkpoint | First fully separated | End of training |
|---|---|---|---|
| 1 | 1.00 | eval 9 of 297 | 1.00 |
| 2 | 1.00 | eval 9 of 297 | 1.00 |
| 3 | 1.00 | eval 15 of 297 | 0.67 (− and × merged into one rule after eval 213) |

Best evaluation error (upstream metric: squared error summed over the 20 steps):
0.0005, 0.0008, 0.0030. README: 0.0004–0.0006.

Error by test sequence length (trained on 20; summed over steps; mean [min–max]):

| Length | 10 | 20 | 30 | 40 | 50 |
|---|---|---|---|---|---|
| **NPS** | **0.0005** [0.0002–0.0012] | **0.0012** [0.0005–0.0024] | **0.0025** [0.0011–0.0047] | **0.0073** [0.0015–0.0135] | **0.0059** [0.0028–0.0092] |
| Baseline (21.7K params) | 0.0007 [0.0006–0.0010] | 0.0060 [0.0039–0.0082] | 0.0123 [0.0109–0.0142] | 0.0183 [0.0163–0.0221] | 0.0327 [0.0232–0.0419] |
| Baseline, wide (~70K params) | 0.0026 [0.0015–0.0041] | 0.0162 [0.0103–0.0271] | 0.0344 [0.0266–0.0459] | 0.0489 [0.0350–0.0631] | 0.0724 [0.0575–0.0807] |
| *README (one seed)* | *0.0003* | *0.0005* | *0.0008* | *0.0014* | *0.0018* |

Seed 1 matches the README closely (0.0002 … 0.0028); seeds 2 and 3 are worse
at long lengths (seed 3 is the one whose best checkpoint came before its rules
later merged, and whose best error was 0.0030).

### What this means

- **Reproduces.** Rule slots specialise to one operation each, early and in
  every seed, with no supervision of the assignment. Error grows much more
  slowly with length than the baseline's: 2.5–5.5x lower at lengths 20–50.
- **Not a capacity effect.** The wider baseline is worse, not better.
- **Separation is not guaranteed to persist.** One of three seeds merged two
  rules late in training. Picking the best checkpoint hides that; anything we
  build that depends on stable slots should monitor it.
- **Weaker than "anonymous discovery" sounds.** Because operation identity is
  given, this tests modular routing and reuse, not discovering what the
  operations are. A test closer to our question would hide the operation and
  make the model infer it from context (e.g. from demonstrations).
- The paper's own headline (coordinate arithmetic, MSE ~0.01 vs 0.04) is a
  different task that the repo doesn't ship; I didn't attempt it.

## 3. Experiment B (not built)

`experiment_b_sketch.md` says where Compute-JEPA would plug into ContextRNN:
replace how the task model learns a new task's context program (today, EM on
labelled student trials) with a program decoded from watching a **teacher
network that already does MemoryAnti**, then run the frozen executor with zero
labelled MemoryAnti trials. The oracle-context ceiling measured here (0.60–0.81)
is the most such a method could reach with these executors, and the
ContextRNN curve above is the bar it has to beat on labelled-trial count.

## Files

- `setup.sh`: clone both upstream repos at the pinned commits, install deps.
- `contextrnn/repro.py`: configs, pretraining and the matched-budget few-shot stage; `run_all.sh` runs all 27 jobs; `summarize.py` aggregates.
- `nps/run_upstream.py`: runs the upstream `main.py` / `eval.py` on CPU (no-op `.cuda()`, `np.float` shim). `run_all.sh` (NPS + baseline), `run_wide_baseline.sh`, `summarize.py`.
- `results/contextrnn/`: per method and seed, accuracy on all four tasks at each budget (`*_sd*.json`), the ContextRNN oracle ceiling, and `summary.json`.
- `results/nps/`: per run, the length results and eval-log tail; `summary.json` with rule usage and purity over training.

Cost on 4 CPUs: ContextRNN pretraining 46–58 min per seed, baselines 20–30 min,
few-shot stage under 5 min per run; NPS ~10 min per seed, baselines ~4–7 min.
Checkpoints are not committed (they stay in the sandbox).
