# Observability reconstruction — independent CPU pilot

These are fresh synthetic measurements, not recovered results from the December 16 notes. The original scripts, parameters and metric definitions were not located. No supplied decimal was used to tune the experiment. Run `node experiments/08-observability-reproduction/reproduce.js > /tmp/observability.json`. Three seeds, four recurrent teacher families: 0 linear isolated core; 1 nonlinear isolated core; 2 weakly interacting nonlinear; 3 dense nonlinear. 18-dimensional state, six retained dimensions, six-step horizon, 160 training trajectories, 80 test trajectories per distribution. Ordinary, shifted inputs (mean +1.5), and random single-coordinate initial state edits are independent test sets. NMSE is squared error divided by target energy. Balanced projection uses empirical state covariance (reachability proxy) and finite-horizon empirical Jacobian observability, with dual encoding and decoding. Native projection rollouts are privileged: they call the teacher's transition on reconstructed states. Ridge students execute autonomously, from an initial projected teacher state; derivative supervision uses finite differences. Weight refinement is direct synthetic parameter optimization, not Theta; Jacobian arm uses a coordinate-local surrogate, not full Jacobian matching. Composition regression uses supplied training primitive IDs in the privileged baseline, and no learned factorized embedding. Population tests hold evaluation and support fixed within seed and use nested training batches. No exact categorical agreement, future-output projection, output-only student, mixed-validation or matched latent refinement claims are made. The original reported numbers remain unverified. Frozen GPU queue unchanged.

The earlier [Theta comparison](../process-reconstruction/theta-comparison.md) already confirms 0/128 endpoint, 0/128 trace, 109/128 trace+edit **both edited responses correct**; these are one column, not overall accuracy.

## Results

Raw per-seed records in results.json. Aggregate means below; descriptive only.

```json
{
  "projection": {
    "0/random": {
      "ordinary": 4.199262,
      "shift": 13.201741,
      "edit": 3.762821,
      "cka": 0.911724,
      "rank6": 1
    },
    "0/pca": {
      "ordinary": 0.001399,
      "shift": 0.002138,
      "edit": 0.013213,
      "cka": 0.999965,
      "rank6": 1
    },
    "0/observability": {
      "ordinary": 0,
      "shift": 0,
      "edit": 0,
      "cka": 0.749369,
      "rank6": 1
    },
    "0/balanced": {
      "ordinary": 0,
      "shift": 0,
      "edit": 0,
      "cka": 0.670748,
      "rank6": 1
    },
    "1/random": {
      "ordinary": 0.622799,
      "shift": 1.9048,
      "edit": 0.624349,
      "cka": 0.860374,
      "rank6": 1
    },
    "1/pca": {
      "ordinary": 0.049633,
      "shift": 0.89119,
      "edit": 0.080309,
      "cka": 0.999374,
      "rank6": 1
    },
    "1/observability": {
      "ordinary": 0,
      "shift": 0,
      "edit": 0,
      "cka": 0.622475,
      "rank6": 1
    },
    "1/balanced": {
      "ordinary": 0,
      "shift": 0,
      "edit": 0,
      "cka": 0.577348,
      "rank6": 1
    },
    "2/random": {
      "ordinary": 0.45921,
      "shift": 1.653669,
      "edit": 0.46166,
      "cka": 0.752377,
      "rank6": 0.997124
    },
    "2/pca": {
      "ordinary": 0.086873,
      "shift": 0.33396,
      "edit": 0.13403,
      "cka": 0.999334,
      "rank6": 0.997124
    },
    "2/observability": {
      "ordinary": 0.177583,
      "shift": 0.394961,
      "edit": 0.164782,
      "cka": 0.660781,
      "rank6": 0.997124
    },
    "2/balanced": {
      "ordinary": 0.031492,
      "shift": 0.171738,
      "edit": 0.03874,
      "cka": 0.622891,
      "rank6": 0.997124
    },
    "3/random": {
      "ordinary": 0.623677,
      "shift": 0.464047,
      "edit": 0.65653,
      "cka": 0.845573,
      "rank6": 0.953373
    },
    "3/pca": {
      "ordinary": 0.064762,
      "shift": 0.140621,
      "edit": 0.082753,
      "cka": 0.999375,
      "rank6": 0.953373
    },
    "3/observability": {
      "ordinary": 0.345442,
      "shift": 0.304148,
      "edit": 0.339888,
      "cka": 0.802536,
      "rank6": 0.953373
    },
    "3/balanced": {
      "ordinary": 0.06539,
      "shift": 0.133383,
      "edit": 0.065541,
      "cka": 0.686239,
      "rank6": 0.953373
    }
  },
  "students": {
    "random/traces": {
      "ordinary": 1.88682,
      "edit": 1.705109
    },
    "random/interventions": {
      "ordinary": 1.875719,
      "edit": 1.695036
    },
    "random/derivatives": {
      "ordinary": 1.876531,
      "edit": 1.692584
    },
    "pca/traces": {
      "ordinary": 0.061472,
      "edit": 0.089808
    },
    "pca/interventions": {
      "ordinary": 0.061108,
      "edit": 0.089025
    },
    "pca/derivatives": {
      "ordinary": 0.061243,
      "edit": 0.088427
    },
    "observability/traces": {
      "ordinary": 0.147899,
      "edit": 2.978523
    },
    "observability/interventions": {
      "ordinary": 0.146518,
      "edit": 0.155366
    },
    "observability/derivatives": {
      "ordinary": 0.145401,
      "edit": 0.147291
    },
    "balanced/traces": {
      "ordinary": 0.045582,
      "edit": 11.966259
    },
    "balanced/interventions": {
      "ordinary": 0.044713,
      "edit": 0.051038
    },
    "balanced/derivatives": {
      "ordinary": 0.045195,
      "edit": 0.055388
    }
  },
  "center": {
    "random": {
      "zero": 2.15738,
      "mean": 1.765444
    },
    "pca": {
      "zero": 0.537381,
      "mean": 0.046581
    },
    "observability": {
      "zero": 0.129236,
      "mean": 0.117869
    },
    "balanced": {
      "zero": 0.106082,
      "mean": 0.019481
    }
  },
  "identification": {
    "inverse_tanh": {
      "ordinary": 0.000009,
      "shift": 0.000013,
      "edit": 0.000034
    },
    "nonlinear_refit": {
      "ordinary": 0.000007,
      "shift": 0.000013,
      "edit": 0.000032
    }
  },
  "refinement": {
    "weights": {
      "ordinary": 0.46832,
      "shift": 1.18879,
      "weight": 0.041548
    },
    "behavior": {
      "ordinary": 0.137782,
      "shift": 0.484941,
      "weight": 0.101509
    },
    "hidden": {
      "ordinary": 0.045324,
      "shift": 0.192807,
      "weight": 0.078847
    },
    "jacobian": {
      "ordinary": 0.132679,
      "shift": 0.494395,
      "weight": 0.100485
    },
    "nonlinear_refit": {
      "ordinary": 0.000007,
      "shift": 0.000013,
      "weight": 0.004278
    }
  },
  "composition": {
    "familiar/generic_regression": {
      "nmse": 0.240482
    },
    "familiar/global_fit": {
      "nmse": 0.27549
    },
    "familiar/prior_residual": {
      "nmse": 0.129286
    },
    "familiar/known_training_primitives": {
      "nmse": 0
    },
    "unseen_combinations/generic_regression": {
      "nmse": 0.254838
    },
    "unseen_combinations/global_fit": {
      "nmse": 0.285117
    },
    "unseen_combinations/prior_residual": {
      "nmse": 0.122791
    },
    "unseen_combinations/known_training_primitives": {
      "nmse": 0
    },
    "unseen_primitive/generic_regression": {
      "nmse": 0.391578
    },
    "unseen_primitive/global_fit": {
      "nmse": 0.267964
    },
    "unseen_primitive/prior_residual": {
      "nmse": 0.15958
    },
    "unseen_primitive/known_training_primitives": {
      "nmse": 0.19793
    }
  },
  "population": {
    "1": {
      "nmse": 0.200448
    },
    "2": {
      "nmse": 0.195099
    },
    "4": {
      "nmse": 0.150686
    },
    "6": {
      "nmse": 0.137506
    }
  }
}
```
