# State/operator transfer and limits of representational objectives

New independent synthetic experiments; supplied numerical claims are not recovered. Five deterministic seeds. Run `node experiments/08-observability-reproduction/transfer_controls.js` to regenerate raw records. Weight test uses a two-layer scalar threshold classifier, including exact reciprocal rescaling and near-margin weight perturbations. Spectral counterexample uses a two-coordinate identity dynamical system with signed outputs: preserving smooth readout energy does not preserve signs. Coordinate control compares one-entry-per-row truncation before and after dense orthogonal conjugation, not an unrestricted model class. Pooling counterexample collides distinct orderings of the same tokens; ordered oracle is privileged. Known-factorization control supplies primitive IDs and the tanh family; unseen primitive adaptation gets intermediate traces. No blind discovery claimed.

Transfer qualification uses a four-dimensional linear-in-features recurrent core, nonlinear input features, and high-variance nuisance dynamics, densely rotated into 32 or 40 observed coordinates. The 40-D fixed-gate implementation is algebraically equivalent to the donor core, **not an independently trained GRU**. Same-task and cross-width core laws are identical by construction; related task changes retention, different task changes retention and input operator. State alignment fits on paired anchor inputs; functional state maps use training readouts of the entire core, not future test outputs. Recipient functional encoder has 400 anchor transitions, local operator fit uses 24 transitions, so this is not a 24-observation end-to-end acquisition claim. Recipient-specific readout calibration is allowed across all operator arms. Test rollouts use new input tapes with a four-step teacher initialization, then autonomous execution. Intervention alters an initial core coordinate. The seeded intervention coordinate and magnitude are fixed across all methods within each recipient and test tape; comparisons are descriptive. Ordinary NMSE uses the same evaluation inputs across arms. Donor prior is ridge toward donor parameters, frozen input reuses donor input-feature weights and refits state dynamics. State transfer tests donor/recipient readout-aligned projections, **not empirical balanced truncation**, which was implemented separately in reproduce.js. No direct Theta comparison or evidence of universal geometry. Results do not justify categorically eliminating all weight objectives, PCA, pooled embeddings, output-only learning or JEPA. The counterexamples establish insufficiency in general, not universal empirical inferiority.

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
      "nmse": 0.196546
    },
    "cross_width_gated/donor_pca": {
      "nmse": 0.183588
    },
    "cross_width_gated/donor_functional": {
      "nmse": 0.000121726
    },
    "cross_width_gated/recipient_functional": {
      "nmse": 0.0000993234
    },
    "related/recipient_pca": {
      "nmse": 0.197353
    },
    "related/donor_pca": {
      "nmse": 0.495544
    },
    "related/donor_functional": {
      "nmse": 0.130019
    },
    "related/recipient_functional": {
      "nmse": 0.000063956
    },
    "different/recipient_pca": {
      "nmse": 0.181362
    },
    "different/donor_pca": {
      "nmse": 0.252307
    },
    "different/donor_functional": {
      "nmse": 0.288601
    },
    "different/recipient_functional": {
      "nmse": 0.00000346301
    }
  },
  "transfer": {
    "same/local": {
      "ordinary": 0.000772235,
      "intervention": 0.00220565
    },
    "same/local_strong": {
      "ordinary": 0.0291678,
      "intervention": 0.0416818
    },
    "same/donor_prior": {
      "ordinary": 0.00000352812,
      "intervention": 0.0000278927
    },
    "same/frozen_input": {
      "ordinary": 0.000235344,
      "intervention": 0.00131419
    },
    "same/frozen_all": {
      "ordinary": 0.00000308999,
      "intervention": 0.0000294633
    },
    "cross_width_gated/local": {
      "ordinary": 0.000771919,
      "intervention": 0.00157392
    },
    "cross_width_gated/local_strong": {
      "ordinary": 0.0291853,
      "intervention": 0.0369966
    },
    "cross_width_gated/donor_prior": {
      "ordinary": 0.00000395231,
      "intervention": 0.0000236224
    },
    "cross_width_gated/frozen_input": {
      "ordinary": 0.000235931,
      "intervention": 0.00086095
    },
    "cross_width_gated/frozen_all": {
      "ordinary": 0.00000311207,
      "intervention": 0.0000238479
    },
    "related/local": {
      "ordinary": 0.00170668,
      "intervention": 0.00536668
    },
    "related/local_strong": {
      "ordinary": 0.0542883,
      "intervention": 0.0736309
    },
    "related/donor_prior": {
      "ordinary": 0.00791708,
      "intervention": 0.0140424
    },
    "related/frozen_input": {
      "ordinary": 0.000760197,
      "intervention": 0.00350548
    },
    "related/frozen_all": {
      "ordinary": 0.223822,
      "intervention": 0.233447
    },
    "different/local": {
      "ordinary": 0.000645804,
      "intervention": 0.000654347
    },
    "different/local_strong": {
      "ordinary": 0.0319084,
      "intervention": 0.0324163
    },
    "different/donor_prior": {
      "ordinary": 0.0320301,
      "intervention": 0.0323086
    },
    "different/frozen_input": {
      "ordinary": 5.49642,
      "intervention": 6.59428
    },
    "different/frozen_all": {
      "ordinary": 1.41844,
      "intervention": 1.4139
    }
  },
  "similarity": {
    "same": {
      "cka": 0.951815
    },
    "cross_width_gated": {
      "cka": 0.92228
    },
    "related": {
      "cka": 0.904019
    },
    "different": {
      "cka": 0.91822
    }
  }
}
```
