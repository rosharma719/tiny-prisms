# Cross-time geometry and out-of-span acquisition qualification

Five seeds, standalone Node.js. Reimplements hypotheses, not the supplied numerical tables. Six signed-permutation operations, 36 ordered programs, composition holdout by (i+2j)%4. Function equivalence is tested by signed permutation signatures (two generic probes). Endpoint enumeration has the complete candidate library and exact outputs: with generic continuous inputs it identifies the function in one probe, but ties remain between equivalent programs. Randomly breaks exact ties. Train a per-step softmax classifier on known operator IDs with within-step or cross-time Gram features. Fit on training compositions only; test uses held-out combinations with the same fixed random probe tape within each seed/budget. Known segment boundaries and shared observation probes are privileged. No semantic state decoder, independently trained network, blind segmentation, active query policy, ContextRNN or Theta is run. Orthogonal embeddings differ by realization; ill-conditioned transform has ambient condition number 100 (restricted subspace may be lower); whitening uses pooled probe states from all three steps, regularized Cholesky, no test labels. Nuisance has standard deviation .08. Shuffling permutes the middle state's probe correspondences, not time order. Step rotations independently change the basis per step; no alignment learned. Feature classifiers are trained only on the original condition, so modified conditions also measure robustness to distribution shift. Repeated trials within seed share probe tape and operator law and are not independent teachers. Within-step Gram is invariant under these signed orthogonal operations and should carry little identification signal. Cross-time features are not guaranteed to uniquely distinguish all operators under the supplied probe set.

Out-of-span control: fit source outputs (two of four nonlinear features) or rotated source activations (all four) with identical 96-dimensional random feature bank and 320 source observations. Fit downstream ridge on 24 identical recipient examples, compare joint representation, residual, random-feature regression and true-feature oracle. All source readouts and features are constructed synthetic functions; no neural pretraining or learned representation beyond ridge. Full target mixes in/out-of-span directions; target scalar coefficients fixed; test 256 inputs. Source activation supervision contains strictly more target-relevant information by design. This establishes a favorable mechanism for testing, not real cross-architecture acquisition. Hyperparameters fixed, no validation selection. Raw records and seed means retained.

## Aggregates
```json
{
  "geometry": {
    "4/endpoint_enumeration": {
      "program_exact": 0.474444,
      "function_exact": 1,
      "query_nmse": 0
    },
    "4/endpoint_20": {
      "program_exact": 0.466667,
      "function_exact": 1,
      "query_nmse": 0
    },
    "4/within_step_learned": {
      "program_exact": 0,
      "function_exact": 0.133333,
      "query_nmse": 1.55756
    },
    "4/cross_original": {
      "program_exact": 0.266667,
      "function_exact": 0.333333,
      "query_nmse": 1.18537
    },
    "4/cross_ill": {
      "program_exact": 0.15,
      "function_exact": 0.213333,
      "query_nmse": 1.39837
    },
    "4/cross_whitened": {
      "program_exact": 0.288889,
      "function_exact": 0.377778,
      "query_nmse": 1.00801
    },
    "4/cross_nuisance": {
      "program_exact": 0.266667,
      "function_exact": 0.333333,
      "query_nmse": 1.18092
    },
    "4/cross_step_rotation": {
      "program_exact": 0.0166667,
      "function_exact": 0.0411111,
      "query_nmse": 1.7349
    },
    "4/cross_shuffled": {
      "program_exact": 0.0577778,
      "function_exact": 0.141111,
      "query_nmse": 1.49004
    },
    "8/endpoint_enumeration": {
      "program_exact": 0.51,
      "function_exact": 1,
      "query_nmse": 0
    },
    "8/endpoint_20": {
      "program_exact": 0.5,
      "function_exact": 1,
      "query_nmse": 0
    },
    "8/within_step_learned": {
      "program_exact": 0,
      "function_exact": 0.0888889,
      "query_nmse": 1.55282
    },
    "8/cross_original": {
      "program_exact": 0.511111,
      "function_exact": 0.511111,
      "query_nmse": 0.845884
    },
    "8/cross_ill": {
      "program_exact": 0.23,
      "function_exact": 0.282222,
      "query_nmse": 1.26367
    },
    "8/cross_whitened": {
      "program_exact": 0.533333,
      "function_exact": 0.555556,
      "query_nmse": 0.799708
    },
    "8/cross_nuisance": {
      "program_exact": 0.511111,
      "function_exact": 0.511111,
      "query_nmse": 0.845884
    },
    "8/cross_step_rotation": {
      "program_exact": 0.00555556,
      "function_exact": 0.02,
      "query_nmse": 1.7275
    },
    "8/cross_shuffled": {
      "program_exact": 0.0288889,
      "function_exact": 0.104444,
      "query_nmse": 1.51391
    }
  },
  "span": {
    "in_span/behavior": {
      "nmse": 0.000829941
    },
    "in_span/activation": {
      "nmse": 0.00129141
    },
    "in_span/joint": {
      "nmse": 0.00128698
    },
    "in_span/random_feature": {
      "nmse": 0.0239199
    },
    "in_span/oracle": {
      "nmse": 0.00000166062
    },
    "in_span/behavior_residual": {
      "nmse": 0.00198229
    },
    "out_of_span/behavior": {
      "nmse": 0.341708
    },
    "out_of_span/activation": {
      "nmse": 0.00433374
    },
    "out_of_span/joint": {
      "nmse": 0.00433412
    },
    "out_of_span/random_feature": {
      "nmse": 0.113706
    },
    "out_of_span/oracle": {
      "nmse": 0.00000804343
    },
    "out_of_span/behavior_residual": {
      "nmse": 0.127723
    },
    "full/behavior": {
      "nmse": 0.213589
    },
    "full/activation": {
      "nmse": 0.00308639
    },
    "full/joint": {
      "nmse": 0.00308146
    },
    "full/random_feature": {
      "nmse": 0.0935481
    },
    "full/oracle": {
      "nmse": 0.00000652536
    },
    "full/behavior_residual": {
      "nmse": 0.0817258
    }
  }
}
```
