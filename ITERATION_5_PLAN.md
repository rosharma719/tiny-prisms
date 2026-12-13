# Iteration 5 — Rule representations in a frozen recurrent model

## Replication and confirmation

Audit both Iteration 4 ledgers. Reconstruct qualification and label the archived native greedy outputs against their seeded grids. Report both discordant counts and a two-sided exact paired test. Label any decoded grid outside the three designated outcomes separately from an empty or unparseable output.

The new fixed confirmation pool starts at seed 905000, with 64 seeds per family and a stride of 1000 between families. Panel selection uses the established fixture and pools both orientations. The fresh families are horizontal versus vertical reflection, opposing quarter-turns, and two palette swaps. The same six factual native teacher-forced exact checks determine qualification for every pair before the intervention. The decisive donor has a different rule and a different answer. For invertible transforms, fixing the rule and answer fixes the test input, so identical-rule/identical-answer cells share that input. Demonstrations remain independently sampled. The decisive cell uses an independently sampled donor answer and its corresponding source scene.

Compare the late joint full-state patch with identity and tokenwise norm-matched noise. Report family counts and uncertainty, as well as paired scene tests within families. Aim for at least 100 qualified confirmation pairs across families. Report outcomes on all qualified pairs, with denominators for qualification and gating.

## Distributed alignment search

Use Stanford NLP's pyvene 0.1.8 orthogonal low-rank intervention and freeze every mdlARC parameter. Learn the interchangeable representation with native counterfactual token cross-entropy. Fit on panel scenes starting at seed 903000 and select with a separate panel development set starting at seed 904000. Evaluate native greedy exact outcomes on the fixed confirmation pool. All other families are withheld from gradients and model selection. [Distributed Alignment Search](https://proceedings.mlr.press/v236/geiger24a.html), [pyvene intervention](https://stanfordnlp.github.io/pyvene/docs/api/pyvene.models.interventions.LowRankRotatedSpaceIntervention.html)

The staged screen covers loops 1–6 at joint positions and rank 16, compares demonstration and query positions at the best loop, and compares ranks 4, 64 and 128 at the best location. This screens all requested values with eleven fits. At confirmation compare the selected intervention with a full late patch, its same-rank random initialization, per-token norm-matched noise, a shuffled donor, and identity. The shuffled arm uses a distinct compatible donor scene in the same family and balances the donor rule within each token layout. The controls are fixed before inspecting the confirmation outcomes. The optional reverse-panel run reuses the fixed panel scenes with rule roles exchanged as a directionality check. Its outcomes remain exploratory.

For the held-out scene gate, require at least 60% exact counterfactual outputs on panel scenes and at least a 10 percentage point advantage over each negative control, with positive paired evidence at the 5% level. The original disruptive full patch provides a performance reference. For generalization assess the paired advantage on whole unseen families at the 5% level, using a two-sided family sign-flip test against the strongest negative baseline and reporting the limits imposed by the number of independent families. Additional unseen families would be necessary if only three pass qualification. Scene-level tests within withheld families describe evidence for these particular families.

## Recurrence and frozen recipients

Score the two candidate answers when demonstration evidence agrees or conflicts, varying counts, position, and recurrence depth. Interpret these curves as behavioral probes. If the scene gate passes, compare projected states against coherent A and B trajectories at each depth. Measure the signed coordinate along that scene-specific difference and the residual perpendicular to it. On two-to-one conflicts, compare early-exit counterfactual exactness with and without the learned intervention. Define stabilization as a correct majority-rule output at that depth and every later measured depth. Use these measurements to distinguish behavioral convergence from the stronger claim that the network explicitly represents competing hypotheses.

Evaluate frozen Qwen2.5-0.5B, Qwen2.5-Math-1.5B, DeepSeek-R1-Distill-Qwen-1.5B and the released eight-step Recurrent TinyLlama on official MLC examples, a stratified Reasoning Gym chain-sum panel and stratified integer MATH-500 questions. Record forced choice separately from exact greedy generation. This frozen screen evaluates the competence and teacher-gap prerequisites. Ordinary adaptation is a follow-on only for a suitable setting. Keep SmolLM2 induction, transfer, NoT, Theta and external GPU allocations paused.

## Reproduction

Run from the repository root after preparing the pinned Iteration 3 assets and dependencies. To fetch the newly pinned TinyLlama subset, use `atlas.iteration3.assets.acquire` with the `smcleish/Recurrent-TinyLlama-3T-train-recurrence-8` manifest entry. Its release uses Transformers 4.53.1 in a separate environment. Preserve the current environment for Qwen and pyvene. [Recurrent TinyLlama release](https://huggingface.co/smcleish/Recurrent-TinyLlama-3T-train-recurrence-8/tree/e0f417091c82756b6e66f54412d973fd9b742e9f)

```sh
PY=runs/emergence/theta-env/bin/python
uv pip install --python "$PY" -r configs/iteration5-requirements.txt
"$PY" -m atlas.iteration5.factorial audit
"$PY" -m atlas.iteration5.factorial replay
"$PY" -m atlas.iteration5.factorial replicate
"$PY" -m atlas.iteration5.das
"$PY" -m atlas.iteration5.das --reverse-panel
"$PY" -m atlas.iteration5.chronology
"$PY" -m atlas.iteration5.qualification qwen-calibration
"$PY" -m atlas.iteration5.qualification qwen-math-base
"$PY" -m atlas.iteration5.qualification qwen-r1-distill
uv venv --python "$PY" runs/iteration5/raven-env
uv pip install --python runs/iteration5/raven-env/bin/python "torch==2.15.0" "transformers==4.53.1" accelerate -e runs/iteration3/upstream/reasoning-gym
runs/iteration5/raven-env/bin/python -m atlas.iteration5.qualification recurrent-tinyllama
"$PY" -m atlas.iteration5.report
"$PY" -m atlas.iteration5.chronology --project-das
```

Raw ledgers and learned alignment weights are written under `runs/iteration5`.
