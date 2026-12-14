# Experiment B sketch: Compute-JEPA as ContextRNN's "what" system

Not built. This note says where Compute-JEPA would plug into the reproduced
ContextRNN, and what it would have to observe for the test to be about
learning from other networks.

## What the "what" system does today

In the released code the "what" system is `task_model.TaskModel`, a hidden
Markov model over a shared vocabulary of epochs z (for this task family:
`F/D`, `S`, `R_M_P`, `R_M_A`). Per task c it keeps a transition matrix
`Lambda[c]` over epochs, and shared Gaussian emission means `Q[x, z]`.

- Pretraining: `learn_single_trial` runs online EM on each trial's inputs
  **and targets** (s, y) to fit `Lambda[c]` and `Q`.
- Test time: `task_model_inference(task_model, c, s)` runs the forward pass
  on the inputs only and returns a soft context `z_t` at every step.
- The "how" system (`CXTRNN`) consumes `z_t`: it gates rank-3 recurrent
  components and selects per-context input and output layers.

The few-shot result we reproduced is: the executor is frozen; on MemoryAnti
the HMM only has to learn a new `Lambda[ANTI_M]` (the order F/D -> S -> F/D
-> R_M_A), because every epoch it needs already exists. That is why it needs
so few trials. What gets learned on the new task is a short sequencing
program over known contexts, using labelled trials (s, y).

## The plug-in point

The cleanest interface is the per-task transition prior `Lambda[c]`
(equivalently, a sequence over known contexts), not the per-step `z_t`:

```
teacher observations  --Compute-JEPA-->  Lambda_hat[new task]  --> existing HMM forward pass on s --> z_t --> frozen CXTRNN
```

Keeping the HMM's forward pass on s means the student runs without the
teacher at test time, and only the task's structure is transferred.

## Who is observed, and when

For this to test learning from other networks, Compute-JEPA must watch a
**teacher network that already performs the held-out task**, and produce
`Lambda_hat` with **zero labelled MemoryAnti trials** on the student side.

1. Teachers. Train independent networks (for example monolithic leaky RNNs,
   several seeds and widths) on each task of a larger family: the six tasks
   of the paper plus M'Pro/M'Anti. Hold out MemoryAnti teachers from
   Compute-JEPA training.
2. Compute-JEPA pretraining. Observe teacher hidden trajectories (and
   optionally local Jacobians) on probe trials. Learn a segment-level
   representation of "which operation is running now".
3. Readout to the student's vocabulary. Fit a small map from the JEPA code
   of a teacher segment to the student's existing contexts, using the
   pretraining tasks only (Ps, As, Pm), where the student's HMM already
   assigns contexts. This is the only bridge between the two networks.
4. Test. Watch a MemoryAnti teacher on N unlabelled probe trials, decode the
   sequence of contexts, set `Lambda_hat[ANTI_M]`, run the frozen student on
   fresh MemoryAnti test trials. Count N (teacher observations) and K
   (labelled student trials, 0 in the main condition) separately.

## Arms (same frozen executor in all)

| Arm | Source of the new task's context program | Labelled MemoryAnti trials |
|---|---|---|
| Released HMM (reproduced here) | EM on student trials (s, y) | K = 1..512 |
| Oracle | true epoch order | 0 |
| Compute-JEPA, matched teacher | decoded from a MemoryAnti teacher | 0, then K small |
| Compute-JEPA, wrong teacher | decoded from a MemoryPro teacher | 0 |
| Same readout, no teacher | decoded from the raw task stream (s, y) | K |
| Shuffled teacher states | decoded from time-shuffled teacher trajectories | 0 |

The "no teacher" arm is the control the coordinator raised: if it matches
the teacher arm, Compute-JEPA is just another task-inference module and the
experiment says nothing about learning from networks. The "wrong teacher"
arm should fail (it would produce the MemoryPro program).

## What would count

- Compute-JEPA with a matched teacher reaches the HMM's K = 40 accuracy with
  K = 0, and the wrong-teacher and shuffled arms do not.
- Report teacher-observation cost N alongside K, since watching a teacher is
  not free.
- A harder follow-up: a held-out task that needs a context the student does
  not have yet (a new epoch type). There the "how" system must also grow a
  component, which is where the Neurocoder-style library would come in.
