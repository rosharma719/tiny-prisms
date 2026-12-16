# Unified support-query computational context pilot

Three seeds; 16 independently trained endpoint-supervised two-input/two-output MLP teachers per seed from two nonlinear families (saturating, oscillatory), 12 held-out teachers per seed including a third multiplicative family never observed in source pretraining. Teacher widths six, 192 training points, 500 Adam steps; qualify against independently sampled generator outputs, report errors without excluding failed teachers. Actual target is the trained teacher's residual function, not symbolic ground truth. Dynamics defined externally by x_next=0.65*x+0.25*f_teacher(x), so rollout is a repeated composition of learned functions, not a trained recurrent graph reasoner. 96 fixed observations per source teacher, same across learned arms. All arms evaluate the same nested support and query sets. Fixed random nonlinear query features plus input and bias; no supplied operator label or generative features. Mathematical pipeline proxy: empirical Gaussian coefficient prior from ridge fits of source teacher functions, adaptive ridge posterior fit with support-only leave-one-out regularization selection. Generic ridge uses identity covariance and zero mean. This is not the full structural/feature bank pipeline from the earlier tables. Learned model pools support feature-output products, output second moments, support count and optional mean teacher Jacobian entries; a trainable 14-wide tanh context encoder and conditional linear decoder predict coefficients on fixed query features. Same architecture and initialization across all learned arms, 1800 support-query Adam updates and common episodes. Behavioral and distilled arms receive no test derivatives; privileged arm receives exact teacher Jacobians in addition to outputs. Distilled arm uses pipeline predictions for the first 600 of 1800 updates, then teacher outputs. Distillation is behavioral only, not structural discovery. Derivative observation counts and source computation not matched; mathematical pipeline fits once on bank, learned arms revisit bank; no compute-matched claim. Training objective one-step residual prediction, autonomous six-step rollout is evaluation only. Held-out operands, teacher identities and multiplicative family; no novel compositions of distinct operators, no raw weight encoding, alignment, unknown boundaries, CLRS or Theta. Report per-seed records and qualification. Run node experiments/08-observability-reproduction/unified_context.js.

## Aggregates
```json
{
  "qualification": {
    "source/0": {
      "error": 0.0177906
    },
    "source/1": {
      "error": 0.286215
    },
    "held/0": {
      "error": 0.017413
    },
    "held/1": {
      "error": 0.349843
    },
    "held/2": {
      "error": 0.240617
    }
  },
  "results": {
    "held_teacher/4/ridge": {
      "one_step_residual": 0.297158,
      "rollout6": 1.8328
    },
    "held_teacher/4/math_prior": {
      "one_step_residual": 0.318543,
      "rollout6": 2.50422
    },
    "held_teacher/4/behavior": {
      "one_step_residual": 0.444358,
      "rollout6": 1.41218
    },
    "held_teacher/4/privileged": {
      "one_step_residual": 0.298811,
      "rollout6": 2.45855
    },
    "held_teacher/4/distilled": {
      "one_step_residual": 0.45034,
      "rollout6": 1.28375
    },
    "held_teacher/8/ridge": {
      "one_step_residual": 0.255931,
      "rollout6": 0.686872
    },
    "held_teacher/8/math_prior": {
      "one_step_residual": 0.144939,
      "rollout6": 0.667743
    },
    "held_teacher/8/behavior": {
      "one_step_residual": 0.345619,
      "rollout6": 1.2443
    },
    "held_teacher/8/privileged": {
      "one_step_residual": 0.268856,
      "rollout6": 2.24294
    },
    "held_teacher/8/distilled": {
      "one_step_residual": 0.348552,
      "rollout6": 1.10209
    },
    "held_teacher/16/ridge": {
      "one_step_residual": 0.150617,
      "rollout6": 0.458224
    },
    "held_teacher/16/math_prior": {
      "one_step_residual": 0.0796348,
      "rollout6": 0.537136
    },
    "held_teacher/16/behavior": {
      "one_step_residual": 0.297665,
      "rollout6": 1.01757
    },
    "held_teacher/16/privileged": {
      "one_step_residual": 0.243847,
      "rollout6": 2.34458
    },
    "held_teacher/16/distilled": {
      "one_step_residual": 0.306372,
      "rollout6": 0.878768
    },
    "unseen_family/4/ridge": {
      "one_step_residual": 1.94997,
      "rollout6": 2.015
    },
    "unseen_family/4/math_prior": {
      "one_step_residual": 2.21729,
      "rollout6": 1.22668
    },
    "unseen_family/4/behavior": {
      "one_step_residual": 2.12606,
      "rollout6": 1.09401
    },
    "unseen_family/4/privileged": {
      "one_step_residual": 1.95481,
      "rollout6": 1.03448
    },
    "unseen_family/4/distilled": {
      "one_step_residual": 2.08638,
      "rollout6": 1.13906
    },
    "unseen_family/8/ridge": {
      "one_step_residual": 0.830237,
      "rollout6": 0.824659
    },
    "unseen_family/8/math_prior": {
      "one_step_residual": 0.963479,
      "rollout6": 2.31008
    },
    "unseen_family/8/behavior": {
      "one_step_residual": 1.89994,
      "rollout6": 1.05743
    },
    "unseen_family/8/privileged": {
      "one_step_residual": 1.58746,
      "rollout6": 1.01985
    },
    "unseen_family/8/distilled": {
      "one_step_residual": 1.91083,
      "rollout6": 1.12071
    },
    "unseen_family/16/ridge": {
      "one_step_residual": 0.355206,
      "rollout6": 0.512854
    },
    "unseen_family/16/math_prior": {
      "one_step_residual": 0.389357,
      "rollout6": 1.82771
    },
    "unseen_family/16/behavior": {
      "one_step_residual": 1.79018,
      "rollout6": 1.06158
    },
    "unseen_family/16/privileged": {
      "one_step_residual": 1.46333,
      "rollout6": 1.06672
    },
    "unseen_family/16/distilled": {
      "one_step_residual": 1.81956,
      "rollout6": 1.13226
    }
  }
}
```
