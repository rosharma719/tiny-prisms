# Stage-aware identification, withheld primitive, segmentation and observability rank

Five seeds; independent synthetic qualification, not replication of supplied numbers. Run `node experiments/08-observability-reproduction/stage_controls.js`. Six signed permutations, 27 train and nine held-out ordered compositions; fit known operator bank using training labels and canonical states. At test, paired stage-specific controlled calibration of 12 canonical anchors per stage (privileged access) vs one shared map over all the same anchors. No natural intermediate labels on query trajectories, but calibration explicitly provides semantic coordinates and stage boundaries. No trained teachers. Fixed global orthogonal or independent stage rotations, widths seven or eleven, matched noisy observations, same query and edit draws per condition. Endpoint filter has full candidate library and exact endpoint outputs. Continuous fit learns separate matrices from aligned transitions, not discrete codes; score NMSE. Edits are canonical coordinate perturbations, not neural unit interventions. No active query search, native ContextRNN, Theta or CLRS execution.

Withheld primitive: novel linear transformation after a known signed permutation; fixed bank selects best item at the same budget. Continuous fit gets exact stage anchors. Direct endpoint regression receives equivalent information because first transform is invertible. No transfer advantage assumed. Segmentation: no supplied boundaries; shared basis and synchronized microstep clock provided. Detect changes in ridge transition fits, compare fixed thresholds .2/.5/1, report all; adjacent identical operators are unidentifiable and not counted as boundaries. No learned segmentation or neural teachers. Rank: twelve-dimensional Gaussian latent, supervised inversion from noisy rank-r readouts with 256 source labels; full rank condition number 100 vs 1. Matched internal data reused across rank arms. These are favorable and negative controls, not end-to-end acquisition.

## Aggregates
```json
{
  "stage": {
    "8/global/endpoint": {
      "program": 0.488889,
      "function": 1,
      "edit": 0.602083,
      "nmse": 0,
      "edit_nmse": 0.136182
    },
    "8/global/shared": {
      "program": 1,
      "function": 1,
      "edit": 1,
      "nmse": 0,
      "edit_nmse": 0
    },
    "8/global/shared_filter": {
      "program": 1,
      "function": 1,
      "edit": 1,
      "nmse": 0,
      "edit_nmse": 0
    },
    "8/global/shared_continuous": {
      "program": null,
      "function": 0,
      "edit": 0,
      "nmse": 0.00128044,
      "edit_nmse": 0.00129084
    },
    "8/global/stage": {
      "program": 1,
      "function": 1,
      "edit": 1,
      "nmse": 0,
      "edit_nmse": 0
    },
    "8/global/stage_filter": {
      "program": 1,
      "function": 1,
      "edit": 1,
      "nmse": 0,
      "edit_nmse": 0
    },
    "8/global/stage_continuous": {
      "program": null,
      "function": 0,
      "edit": 0,
      "nmse": 0.00157505,
      "edit_nmse": 0.00157904
    },
    "8/stage/endpoint": {
      "program": 0.488889,
      "function": 1,
      "edit": 0.602083,
      "nmse": 0,
      "edit_nmse": 0.136182
    },
    "8/stage/shared": {
      "program": 0.933333,
      "function": 0.933333,
      "edit": 0.933333,
      "nmse": 0.0945268,
      "edit_nmse": 0.0810363
    },
    "8/stage/shared_filter": {
      "program": 1,
      "function": 1,
      "edit": 1,
      "nmse": 0,
      "edit_nmse": 0
    },
    "8/stage/shared_continuous": {
      "program": null,
      "function": 0,
      "edit": 0,
      "nmse": 2.67637,
      "edit_nmse": 2.39345
    },
    "8/stage/stage": {
      "program": 1,
      "function": 1,
      "edit": 1,
      "nmse": 0,
      "edit_nmse": 0
    },
    "8/stage/stage_filter": {
      "program": 1,
      "function": 1,
      "edit": 1,
      "nmse": 0,
      "edit_nmse": 0
    },
    "8/stage/stage_continuous": {
      "program": null,
      "function": 0,
      "edit": 0,
      "nmse": 0.00136096,
      "edit_nmse": 0.00141903
    },
    "16/global/endpoint": {
      "program": 0.444444,
      "function": 1,
      "edit": 0.559028,
      "nmse": 0,
      "edit_nmse": 0.153558
    },
    "16/global/shared": {
      "program": 1,
      "function": 1,
      "edit": 1,
      "nmse": 0,
      "edit_nmse": 0
    },
    "16/global/shared_filter": {
      "program": 1,
      "function": 1,
      "edit": 1,
      "nmse": 0,
      "edit_nmse": 0
    },
    "16/global/shared_continuous": {
      "program": null,
      "function": 0,
      "edit": 0,
      "nmse": 0.000474029,
      "edit_nmse": 0.000479014
    },
    "16/global/stage": {
      "program": 1,
      "function": 1,
      "edit": 1,
      "nmse": 0,
      "edit_nmse": 0
    },
    "16/global/stage_filter": {
      "program": 1,
      "function": 1,
      "edit": 1,
      "nmse": 0,
      "edit_nmse": 0
    },
    "16/global/stage_continuous": {
      "program": null,
      "function": 0,
      "edit": 0,
      "nmse": 0.000813102,
      "edit_nmse": 0.000823157
    },
    "16/stage/endpoint": {
      "program": 0.444444,
      "function": 1,
      "edit": 0.559028,
      "nmse": 0,
      "edit_nmse": 0.153558
    },
    "16/stage/shared": {
      "program": 0.866667,
      "function": 0.866667,
      "edit": 0.866667,
      "nmse": 0.263361,
      "edit_nmse": 0.247021
    },
    "16/stage/shared_filter": {
      "program": 1,
      "function": 1,
      "edit": 1,
      "nmse": 0,
      "edit_nmse": 0
    },
    "16/stage/shared_continuous": {
      "program": null,
      "function": 0,
      "edit": 0,
      "nmse": 2.04946,
      "edit_nmse": 2.56237
    },
    "16/stage/stage": {
      "program": 1,
      "function": 1,
      "edit": 1,
      "nmse": 0,
      "edit_nmse": 0
    },
    "16/stage/stage_filter": {
      "program": 1,
      "function": 1,
      "edit": 1,
      "nmse": 0,
      "edit_nmse": 0
    },
    "16/stage/stage_continuous": {
      "program": null,
      "function": 0,
      "edit": 0,
      "nmse": 0.000785194,
      "edit_nmse": 0.000774691
    }
  },
  "novel": {
    "1/fixed_library": {
      "nmse": 1.66644
    },
    "1/continuous": {
      "nmse": 0.651749
    },
    "1/direct": {
      "nmse": 0.651746
    },
    "2/fixed_library": {
      "nmse": 1.57552
    },
    "2/continuous": {
      "nmse": 0.363766
    },
    "2/direct": {
      "nmse": 0.363765
    },
    "4/fixed_library": {
      "nmse": 1.32775
    },
    "4/continuous": {
      "nmse": 0.000475993
    },
    "4/direct": {
      "nmse": 0.000475577
    },
    "8/fixed_library": {
      "nmse": 1.34205
    },
    "8/continuous": {
      "nmse": 0.0000193739
    },
    "8/direct": {
      "nmse": 0.0000193116
    },
    "16/fixed_library": {
      "nmse": 1.39648
    },
    "16/continuous": {
      "nmse": 0.00000108417
    },
    "16/direct": {
      "nmse": 0.0000010818
    },
    "32/fixed_library": {
      "nmse": 1.36228
    },
    "32/continuous": {
      "nmse": 1.95032e-7
    },
    "32/direct": {
      "nmse": 1.95456e-7
    }
  },
  "boundary": {
    "1": {
      "exact": 1,
      "truth": 1.74,
      "found": 1.74,
      "tp": 1.74
    },
    "0.2": {
      "exact": 0.68,
      "truth": 1.74,
      "found": 2.16,
      "tp": 1.74
    },
    "0.5": {
      "exact": 1,
      "truth": 1.74,
      "found": 1.74,
      "tp": 1.74
    }
  },
  "rank": {
    "3/1": {
      "behavior": 0.756981,
      "internal": 0.0105195
    },
    "6/1": {
      "behavior": 0.50892,
      "internal": 0.0105195
    },
    "9/1": {
      "behavior": 0.262737,
      "internal": 0.0105195
    },
    "12/1": {
      "behavior": 0.0102638,
      "internal": 0.0105195
    },
    "12/100": {
      "behavior": 0.5134,
      "internal": 0.0105195
    }
  }
}
```
