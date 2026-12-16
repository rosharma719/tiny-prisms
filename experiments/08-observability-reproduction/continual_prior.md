# Sequential expansion versus storage: synthetic consolidation control

Five seeds; fixed 32 random tanh features; six initial tasks from one three-feature nonlinear family, followed by 15 scalar tasks alternating two further families in a fixed 1,1,2 pattern. Each task has 64 support and 128 held-out query inputs. Acquisition is scored at 4/8/16/32 support examples BEFORE the full support is used to update the prior. Frozen baseline, generic ridge, task-specific residual (not reused), incremental learned expansion (orthogonalized full-support ridge coefficient), matched random expansion and joint replay PCA on all full-support coefficient estimates. Rank grows one per task in expansion arms; no adaptive novelty threshold, no pruning, no gradient-trained recurrent executor. Joint replay uses all historical coefficient estimates, not raw data; retention refits readouts on original 64 support examples (recoverability with replay, not no-replay retention). Independent storage uses generic full-support ridge with per-task parameter storage; reported rank is proxy for storage size, not literal matrix rank; intercept costs omitted. Same evidence per task but compute and memory not matched; common feature architecture and source/target tasks. No independently trained neural teachers, nonlinear operator dynamics, cross-architecture transfer, or causal interventions. These results qualify statistical feature reuse only. Run `node experiments/08-observability-reproduction/continual_prior.js`.

## Acquisition
```json
{
  "4/early/generic": {
    "error": 2.45863,
    "rank": 32
  },
  "4/early/frozen": {
    "error": 3.39862,
    "rank": 3
  },
  "4/early/consolidated": {
    "error": 3.4983,
    "rank": 4
  },
  "4/early/random_expansion": {
    "error": 3.58559,
    "rank": 4
  },
  "4/early/joint_replay": {
    "error": 3.50372,
    "rank": 4
  },
  "4/early/independent_residual": {
    "error": 3.80203,
    "rank": 35
  },
  "8/early/generic": {
    "error": 1.11051,
    "rank": 32
  },
  "8/early/frozen": {
    "error": 1.96461,
    "rank": 3
  },
  "8/early/consolidated": {
    "error": 1.91714,
    "rank": 4
  },
  "8/early/random_expansion": {
    "error": 2.23444,
    "rank": 4
  },
  "8/early/joint_replay": {
    "error": 1.90829,
    "rank": 4
  },
  "8/early/independent_residual": {
    "error": 1.69791,
    "rank": 35
  },
  "16/early/generic": {
    "error": 0.564753,
    "rank": 32
  },
  "16/early/frozen": {
    "error": 1.47967,
    "rank": 3
  },
  "16/early/consolidated": {
    "error": 1.44794,
    "rank": 4
  },
  "16/early/random_expansion": {
    "error": 1.52419,
    "rank": 4
  },
  "16/early/joint_replay": {
    "error": 1.43851,
    "rank": 4
  },
  "16/early/independent_residual": {
    "error": 0.701794,
    "rank": 35
  },
  "32/early/generic": {
    "error": 0.206766,
    "rank": 32
  },
  "32/early/frozen": {
    "error": 1.12928,
    "rank": 3
  },
  "32/early/consolidated": {
    "error": 1.02833,
    "rank": 4
  },
  "32/early/random_expansion": {
    "error": 1.11862,
    "rank": 4
  },
  "32/early/joint_replay": {
    "error": 1.0253,
    "rank": 4
  },
  "32/early/independent_residual": {
    "error": 0.218494,
    "rank": 35
  },
  "4/middle/generic": {
    "error": 2.37553,
    "rank": 32
  },
  "4/middle/frozen": {
    "error": 3.97333,
    "rank": 3
  },
  "4/middle/consolidated": {
    "error": 1.89136,
    "rank": 8.5
  },
  "4/middle/random_expansion": {
    "error": 2.97854,
    "rank": 8.5
  },
  "4/middle/joint_replay": {
    "error": 2.03363,
    "rank": 8.5
  },
  "4/middle/independent_residual": {
    "error": 4.59772,
    "rank": 35
  },
  "8/middle/generic": {
    "error": 1.09397,
    "rank": 32
  },
  "8/middle/frozen": {
    "error": 2.15829,
    "rank": 3
  },
  "8/middle/consolidated": {
    "error": 0.981461,
    "rank": 8.5
  },
  "8/middle/random_expansion": {
    "error": 1.90576,
    "rank": 8.5
  },
  "8/middle/joint_replay": {
    "error": 1.00969,
    "rank": 8.5
  },
  "8/middle/independent_residual": {
    "error": 1.66321,
    "rank": 35
  },
  "16/middle/generic": {
    "error": 0.483002,
    "rank": 32
  },
  "16/middle/frozen": {
    "error": 1.46694,
    "rank": 3
  },
  "16/middle/consolidated": {
    "error": 0.494151,
    "rank": 8.5
  },
  "16/middle/random_expansion": {
    "error": 1.29809,
    "rank": 8.5
  },
  "16/middle/joint_replay": {
    "error": 0.510112,
    "rank": 8.5
  },
  "16/middle/independent_residual": {
    "error": 0.646987,
    "rank": 35
  },
  "32/middle/generic": {
    "error": 0.250298,
    "rank": 32
  },
  "32/middle/frozen": {
    "error": 1.14457,
    "rank": 3
  },
  "32/middle/consolidated": {
    "error": 0.318855,
    "rank": 8.5
  },
  "32/middle/random_expansion": {
    "error": 0.670294,
    "rank": 8.5
  },
  "32/middle/joint_replay": {
    "error": 0.321178,
    "rank": 8.5
  },
  "32/middle/independent_residual": {
    "error": 0.279536,
    "rank": 35
  },
  "4/late/generic": {
    "error": 1.76019,
    "rank": 32
  },
  "4/late/frozen": {
    "error": 3.3059,
    "rank": 3
  },
  "4/late/consolidated": {
    "error": 1.44928,
    "rank": 14.5
  },
  "4/late/random_expansion": {
    "error": 1.89042,
    "rank": 14.5
  },
  "4/late/joint_replay": {
    "error": 1.4714,
    "rank": 14.5
  },
  "4/late/independent_residual": {
    "error": 3.45717,
    "rank": 35
  },
  "8/late/generic": {
    "error": 1.0831,
    "rank": 32
  },
  "8/late/frozen": {
    "error": 1.79984,
    "rank": 3
  },
  "8/late/consolidated": {
    "error": 0.763659,
    "rank": 14.5
  },
  "8/late/random_expansion": {
    "error": 1.30973,
    "rank": 14.5
  },
  "8/late/joint_replay": {
    "error": 0.800566,
    "rank": 14.5
  },
  "8/late/independent_residual": {
    "error": 1.57543,
    "rank": 35
  },
  "16/late/generic": {
    "error": 0.414832,
    "rank": 32
  },
  "16/late/frozen": {
    "error": 1.37978,
    "rank": 3
  },
  "16/late/consolidated": {
    "error": 0.335418,
    "rank": 14.5
  },
  "16/late/random_expansion": {
    "error": 0.680971,
    "rank": 14.5
  },
  "16/late/joint_replay": {
    "error": 0.349896,
    "rank": 14.5
  },
  "16/late/independent_residual": {
    "error": 0.595629,
    "rank": 35
  },
  "32/late/generic": {
    "error": 0.213869,
    "rank": 32
  },
  "32/late/frozen": {
    "error": 1.14334,
    "rank": 3
  },
  "32/late/consolidated": {
    "error": 0.183274,
    "rank": 14.5
  },
  "32/late/random_expansion": {
    "error": 0.358724,
    "rank": 14.5
  },
  "32/late/joint_replay": {
    "error": 0.178939,
    "rank": 14.5
  },
  "32/late/independent_residual": {
    "error": 0.233298,
    "rank": 35
  }
}
```

## Retention
```json
{
  "0/frozen": {
    "error": 0.156989,
    "base_error": 0.00824436,
    "rank": 3
  },
  "0/consolidated": {
    "error": 0.0143799,
    "base_error": 0.0081985,
    "rank": 4
  },
  "0/random_expansion": {
    "error": 0.12011,
    "base_error": 0.00800682,
    "rank": 4
  },
  "0/joint_replay": {
    "error": 0.0149539,
    "base_error": 0.00822137,
    "rank": 4
  },
  "0/independent_storage": {
    "error": 0.0131269,
    "base_error": 0.00813007,
    "rank": 35
  },
  "1/frozen": {
    "error": 0.271734,
    "base_error": 0.00824436,
    "rank": 3
  },
  "1/consolidated": {
    "error": 0.0165272,
    "base_error": 0.00814764,
    "rank": 5
  },
  "1/random_expansion": {
    "error": 0.195715,
    "base_error": 0.00799827,
    "rank": 5
  },
  "1/joint_replay": {
    "error": 0.0179179,
    "base_error": 0.00810142,
    "rank": 5
  },
  "1/independent_storage": {
    "error": 0.0147417,
    "base_error": 0.00813007,
    "rank": 67
  },
  "2/frozen": {
    "error": 0.354745,
    "base_error": 0.00824436,
    "rank": 3
  },
  "2/consolidated": {
    "error": 0.036001,
    "base_error": 0.00818133,
    "rank": 6
  },
  "2/random_expansion": {
    "error": 0.259426,
    "base_error": 0.00809828,
    "rank": 6
  },
  "2/joint_replay": {
    "error": 0.0375104,
    "base_error": 0.00839309,
    "rank": 6
  },
  "2/independent_storage": {
    "error": 0.0334425,
    "base_error": 0.00813007,
    "rank": 99
  },
  "3/frozen": {
    "error": 0.425016,
    "base_error": 0.00824436,
    "rank": 3
  },
  "3/consolidated": {
    "error": 0.0378126,
    "base_error": 0.00808101,
    "rank": 7
  },
  "3/random_expansion": {
    "error": 0.267965,
    "base_error": 0.0080888,
    "rank": 7
  },
  "3/joint_replay": {
    "error": 0.0372368,
    "base_error": 0.00842418,
    "rank": 7
  },
  "3/independent_storage": {
    "error": 0.0351435,
    "base_error": 0.00813007,
    "rank": 131
  },
  "4/frozen": {
    "error": 0.490634,
    "base_error": 0.00824436,
    "rank": 3
  },
  "4/consolidated": {
    "error": 0.039288,
    "base_error": 0.00811586,
    "rank": 8
  },
  "4/random_expansion": {
    "error": 0.264812,
    "base_error": 0.00805526,
    "rank": 8
  },
  "4/joint_replay": {
    "error": 0.0386667,
    "base_error": 0.00846734,
    "rank": 8
  },
  "4/independent_storage": {
    "error": 0.036659,
    "base_error": 0.00813007,
    "rank": 163
  },
  "5/frozen": {
    "error": 0.530301,
    "base_error": 0.00824436,
    "rank": 3
  },
  "5/consolidated": {
    "error": 0.0518566,
    "base_error": 0.00811497,
    "rank": 9
  },
  "5/random_expansion": {
    "error": 0.250848,
    "base_error": 0.00806731,
    "rank": 9
  },
  "5/joint_replay": {
    "error": 0.0512568,
    "base_error": 0.00855317,
    "rank": 9
  },
  "5/independent_storage": {
    "error": 0.0488777,
    "base_error": 0.00813007,
    "rank": 195
  },
  "6/frozen": {
    "error": 0.573419,
    "base_error": 0.00824436,
    "rank": 3
  },
  "6/consolidated": {
    "error": 0.0522168,
    "base_error": 0.00816968,
    "rank": 10
  },
  "6/random_expansion": {
    "error": 0.23223,
    "base_error": 0.00801517,
    "rank": 10
  },
  "6/joint_replay": {
    "error": 0.0511956,
    "base_error": 0.00864034,
    "rank": 10
  },
  "6/independent_storage": {
    "error": 0.0486619,
    "base_error": 0.00813007,
    "rank": 227
  },
  "7/frozen": {
    "error": 0.607993,
    "base_error": 0.00824436,
    "rank": 3
  },
  "7/consolidated": {
    "error": 0.0531411,
    "base_error": 0.00830921,
    "rank": 11
  },
  "7/random_expansion": {
    "error": 0.225241,
    "base_error": 0.00790575,
    "rank": 11
  },
  "7/joint_replay": {
    "error": 0.0526174,
    "base_error": 0.00853915,
    "rank": 11
  },
  "7/independent_storage": {
    "error": 0.0494714,
    "base_error": 0.00813007,
    "rank": 259
  },
  "8/frozen": {
    "error": 0.63638,
    "base_error": 0.00824436,
    "rank": 3
  },
  "8/consolidated": {
    "error": 0.065154,
    "base_error": 0.00840378,
    "rank": 12
  },
  "8/random_expansion": {
    "error": 0.167727,
    "base_error": 0.00780886,
    "rank": 12
  },
  "8/joint_replay": {
    "error": 0.0645747,
    "base_error": 0.00868901,
    "rank": 12
  },
  "8/independent_storage": {
    "error": 0.061774,
    "base_error": 0.00813007,
    "rank": 291
  },
  "9/frozen": {
    "error": 0.661876,
    "base_error": 0.00824436,
    "rank": 3
  },
  "9/consolidated": {
    "error": 0.0650106,
    "base_error": 0.00822424,
    "rank": 13
  },
  "9/random_expansion": {
    "error": 0.152949,
    "base_error": 0.00771762,
    "rank": 13
  },
  "9/joint_replay": {
    "error": 0.0642533,
    "base_error": 0.00780047,
    "rank": 13
  },
  "9/independent_storage": {
    "error": 0.061665,
    "base_error": 0.00813007,
    "rank": 323
  },
  "10/frozen": {
    "error": 0.686263,
    "base_error": 0.00824436,
    "rank": 3
  },
  "10/consolidated": {
    "error": 0.0639162,
    "base_error": 0.00827609,
    "rank": 14
  },
  "10/random_expansion": {
    "error": 0.147385,
    "base_error": 0.00783137,
    "rank": 14
  },
  "10/joint_replay": {
    "error": 0.0631866,
    "base_error": 0.00817868,
    "rank": 14
  },
  "10/independent_storage": {
    "error": 0.0602897,
    "base_error": 0.00813007,
    "rank": 355
  },
  "11/frozen": {
    "error": 0.706271,
    "base_error": 0.00824436,
    "rank": 3
  },
  "11/consolidated": {
    "error": 0.0698716,
    "base_error": 0.00828508,
    "rank": 15
  },
  "11/random_expansion": {
    "error": 0.136131,
    "base_error": 0.00779332,
    "rank": 15
  },
  "11/joint_replay": {
    "error": 0.0691785,
    "base_error": 0.00819114,
    "rank": 15
  },
  "11/independent_storage": {
    "error": 0.0660675,
    "base_error": 0.00813007,
    "rank": 387
  },
  "12/frozen": {
    "error": 0.723708,
    "base_error": 0.00824436,
    "rank": 3
  },
  "12/consolidated": {
    "error": 0.067651,
    "base_error": 0.00825229,
    "rank": 16
  },
  "12/random_expansion": {
    "error": 0.124969,
    "base_error": 0.00790238,
    "rank": 16
  },
  "12/joint_replay": {
    "error": 0.0670601,
    "base_error": 0.00822131,
    "rank": 16
  },
  "12/independent_storage": {
    "error": 0.064001,
    "base_error": 0.00813007,
    "rank": 419
  },
  "13/frozen": {
    "error": 0.740693,
    "base_error": 0.00824436,
    "rank": 3
  },
  "13/consolidated": {
    "error": 0.0655641,
    "base_error": 0.00821905,
    "rank": 17
  },
  "13/random_expansion": {
    "error": 0.115438,
    "base_error": 0.00808577,
    "rank": 17
  },
  "13/joint_replay": {
    "error": 0.0651292,
    "base_error": 0.00841699,
    "rank": 17
  },
  "13/independent_storage": {
    "error": 0.0620471,
    "base_error": 0.00813007,
    "rank": 451
  },
  "14/frozen": {
    "error": 0.756026,
    "base_error": 0.00824436,
    "rank": 3
  },
  "14/consolidated": {
    "error": 0.068965,
    "base_error": 0.00831855,
    "rank": 18
  },
  "14/random_expansion": {
    "error": 0.109704,
    "base_error": 0.00809183,
    "rank": 18
  },
  "14/joint_replay": {
    "error": 0.0686259,
    "base_error": 0.00843095,
    "rank": 18
  },
  "14/independent_storage": {
    "error": 0.0647966,
    "base_error": 0.00813007,
    "rank": 483
  }
}
```
