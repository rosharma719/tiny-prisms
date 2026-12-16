# State/operator transfer and limits of representational objectives

New independent synthetic experiments; supplied numerical claims are not recovered. Five deterministic seeds. Run `node experiments/08-observability-reproduction/transfer_controls.js` to regenerate raw records. Weight test uses a two-layer scalar threshold classifier, including exact reciprocal rescaling and near-margin weight perturbations. Spectral counterexample uses a two-coordinate identity dynamical system with signed outputs: preserving smooth readout energy does not preserve signs. Coordinate control compares one-entry-per-row truncation before and after dense orthogonal conjugation, not an unrestricted model class. Pooling counterexample collides distinct orderings of the same tokens; ordered oracle is privileged. Known-factorization control supplies primitive IDs and the tanh family; unseen primitive adaptation gets intermediate traces. No blind discovery claimed.

Transfer qualification uses a four-dimensional linear-in-features recurrent core, nonlinear input features, and high-variance nuisance dynamics, densely rotated into 32 or 40 observed coordinates. The 40-D fixed-gate implementation is algebraically equivalent to the donor core, **not an independently trained GRU**. Same-task and cross-width core laws are identical by construction; related task changes retention, different task changes retention and input operator. State alignment fits on paired anchor inputs; functional state maps use training readouts of the entire core, not future test outputs. Recipient functional encoder has 400 anchor transitions, local operator fit uses 24 transitions, so this is not a 24-observation end-to-end acquisition claim. Recipient-specific readout calibration is allowed across all operator arms. Test rollouts use new input tapes with a four-step teacher initialization, then autonomous execution. Intervention alters an initial core coordinate. The seeded edit draw is currently per method, not a matched paired intervention; comparisons are descriptive. Ordinary NMSE uses the same evaluation inputs across arms. Donor prior is ridge toward donor parameters, frozen input reuses donor input-feature weights and refits state dynamics. State transfer tests donor/recipient readout-aligned projections, **not empirical balanced truncation**, which was implemented separately in reproduce.js. No direct Theta comparison or evidence of universal geometry. Results do not justify categorically eliminating all weight objectives, PCA, pooled embeddings, output-only learning or JEPA. The counterexamples establish insufficiency in general, not universal empirical inferiority.

## Aggregate means

```json
{
  "weight": {
    "rescale/0.1/": {
      "weight_nmse": 0.810001,
      "agreement": 1
    },
    "rescale/1/": {
      "weight_nmse": 0,
      "agreement": 1
    },
    "rescale/10/": {
      "weight_nmse": 81,
      "agreement": 1
    },
    "perturb//0.00001": {
      "weight_nmse": 1e-10,
      "agreement": 1
    },
    "perturb//0.0001": {
      "weight_nmse": 1e-8,
      "agreement": 0.506
    },
    "perturb//0.0002": {
      "weight_nmse": 4e-8,
      "agreement": 0
    }
  },
  "spectral": {
    "0.1": {
      "spectral_fraction": 0.990099,
      "score_nmse": 0.00990099,
      "decision_agreement": 0.7459,
      "whole_trajectory_agreement": 0.4918
    },
    "0.01": {
      "spectral_fraction": 0.9999,
      "score_nmse": 0.00009999,
      "decision_agreement": 0.7459,
      "whole_trajectory_agreement": 0.4918
    },
    "0.001": {
      "spectral_fraction": 0.999999,
      "score_nmse": 9.99999e-7,
      "decision_agreement": 0.7459,
      "whole_trajectory_agreement": 0.4918
    }
  },
  "coordinates": {
    "sparse": {
      "cka": 1,
      "one_entry_per_row_nmse": 0
    },
    "rotated": {
      "cka": 1,
      "one_entry_per_row_nmse": 0.65043
    }
  },
  "pooling": {
    "": {
      "pooled_error": 0.0903178,
      "ordered_error": 0
    }
  },
  "factorization": {
    "familiar/global_task_regression": {
      "nmse": 0.176794
    },
    "familiar/factorized_known_labels": {
      "nmse": 1.0339e-30
    },
    "familiar/factorized_with_primitive_trace_support": {
      "nmse": 1.0339e-30
    },
    "new_combination/global_task_regression": {
      "nmse": 0.163696
    },
    "new_combination/factorized_known_labels": {
      "nmse": 6.40077e-31
    },
    "new_combination/factorized_with_primitive_trace_support": {
      "nmse": 6.40077e-31
    },
    "new_primitive/global_task_regression": {
      "nmse": 0.106417
    },
    "new_primitive/factorized_known_labels": {
      "nmse": 0.0388041
    },
    "new_primitive/factorized_with_primitive_trace_support": {
      "nmse": 7.71705e-31
    }
  },
  "state": {
    "same/recipient_pca": {
      "nmse": 0.20518
    },
    "same/donor_pca": {
      "nmse": 0.183251
    },
    "same/donor_functional": {
      "nmse": 0.000120791
    },
    "same/recipient_functional": {
      "nmse": 0.0000989101
    },
    "cross_width_gated/recipient_pca": {
      "nmse": 0.187318
    },
    "cross_width_gated/donor_pca": {
      "nmse": 0.195043
    },
    "cross_width_gated/donor_functional": {
      "nmse": 0.000122634
    },
    "cross_width_gated/recipient_functional": {
      "nmse": 0.000100142
    },
    "related/recipient_pca": {
      "nmse": 0.180588
    },
    "related/donor_pca": {
      "nmse": 0.547718
    },
    "related/donor_functional": {
      "nmse": 0.218919
    },
    "related/recipient_functional": {
      "nmse": 0.0000540258
    },
    "different/recipient_pca": {
      "nmse": 0.0714575
    },
    "different/donor_pca": {
      "nmse": 0.294468
    },
    "different/donor_functional": {
      "nmse": 0.175018
    },
    "different/recipient_functional": {
      "nmse": 0.00000328579
    }
  },
  "transfer": {
    "same/local": {
      "ordinary": 0.000772235,
      "intervention": 0.00220565
    },
    "same/local_strong": {
      "ordinary": 0.0291678,
      "intervention": 0.0346092
    },
    "same/donor_prior": {
      "ordinary": 0.00000352812,
      "intervention": 0.0000353712
    },
    "same/frozen_input": {
      "ordinary": 0.000235344,
      "intervention": 0.00115376
    },
    "same/frozen_all": {
      "ordinary": 0.00000308999,
      "intervention": 0.0000282366
    },
    "cross_width_gated/local": {
      "ordinary": 0.000777708,
      "intervention": 0.00197207
    },
    "cross_width_gated/local_strong": {
      "ordinary": 0.0291901,
      "intervention": 0.0360264
    },
    "cross_width_gated/donor_prior": {
      "ordinary": 0.00000391158,
      "intervention": 0.0000480281
    },
    "cross_width_gated/frozen_input": {
      "ordinary": 0.000240302,
      "intervention": 0.00120995
    },
    "cross_width_gated/frozen_all": {
      "ordinary": 0.00000312876,
      "intervention": 0.0000393792
    },
    "related/local": {
      "ordinary": 0.00212843,
      "intervention": 0.00604431
    },
    "related/local_strong": {
      "ordinary": 0.0553963,
      "intervention": 0.0735113
    },
    "related/donor_prior": {
      "ordinary": 0.00827228,
      "intervention": 0.0168672
    },
    "related/frozen_input": {
      "ordinary": 0.00102262,
      "intervention": 0.00521144
    },
    "related/frozen_all": {
      "ordinary": 0.289137,
      "intervention": 0.293532
    },
    "different/local": {
      "ordinary": 0.000409168,
      "intervention": 0.000442162
    },
    "different/local_strong": {
      "ordinary": 0.0155035,
      "intervention": 0.0169683
    },
    "different/donor_prior": {
      "ordinary": 0.0177372,
      "intervention": 0.0185797
    },
    "different/frozen_input": {
      "ordinary": 9.43888,
      "intervention": 10.4317
    },
    "different/frozen_all": {
      "ordinary": 1.2562,
      "intervention": 1.25576
    }
  },
  "similarity": {
    "same": {
      "cka": 0.951815
    },
    "cross_width_gated": {
      "cka": 0.925973
    },
    "related": {
      "cka": 0.921586
    },
    "different": {
      "cka": 0.892569
    }
  }
}
```
