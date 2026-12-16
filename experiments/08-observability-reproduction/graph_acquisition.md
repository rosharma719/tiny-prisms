# Endpoint-only trained graph teacher: trajectory and early-stop supervision

Independent CPU pilot, three seeds, not CLRS or a reproduction of supplied numerical tables. Run `node experiments/08-observability-reproduction/graph_acquisition.js`. Two-channel sigmoid max-message-passing recurrent reasoner, fixed first-channel logistic decision head. Architecture and near-algorithmic initialization strongly favor reachability; teacher trained with endpoint labels only (1,600 Adam updates, manual BPTT, batch four). Distillation arms share initialization, source graphs and minibatches, 1,000 Adam updates. Endpoint arm sees soft final teacher probability; early arm also sees readout at every earlier loop; trajectory arm also sees both hidden channels every loop; shuffled arm replaces node-aligned trajectory targets with cyclically shifted node targets (destructive control). Early and trajectory objectives have different loss forms and scalar counts, not evidence-bit or FLOP matched. Teacher initialization is reported; if already correct, endpoint training cannot establish natural discovery. Graph sizes 8 train, 8/12/16 random test, 32 directed chain repeated identically (one unique chain per seed, not 16 independent graphs). Evaluation uses n recurrent loops, not fixed eight. Qualification reports exact graph correctness and teacher agreement separately. New-task target normalized shortest hop distance (unreachable = n), linear ridge readout fitted on 4/16/64 nested support graphs; same support/query sets across all methods; source task gives only reachability. Readout features include engineered time-mean state, first and last state and source indicator. Teacher final logit and basic degree features controls, random recipient and direct teacher probe. This is readout transfer, not novel operator implantation. No held-out edit, kernel, or CLRS result; early-stop is not a matched evidence-cost contrast. Distinct graph seeds but one teacher per seed and identical architecture, no cross-architecture conclusion. Raw rows contain graph-level scores and seed-level acquisition NMSE/MSE.

## Aggregates
```json
{
  "graph": {
    "teacher/random8": {
      "exact": 0.997396,
      "teacher_exact": 1
    },
    "teacher/random12": {
      "exact": 1,
      "teacher_exact": 1
    },
    "teacher/random16": {
      "exact": 1,
      "teacher_exact": 1
    },
    "teacher/chain32": {
      "exact": 0,
      "teacher_exact": 1
    },
    "teacher_initial/random8": {
      "exact": 0.989583,
      "teacher_exact": 0.992188
    },
    "teacher_initial/random12": {
      "exact": 0.997396,
      "teacher_exact": 0.997396
    },
    "teacher_initial/random16": {
      "exact": 1,
      "teacher_exact": 1
    },
    "teacher_initial/chain32": {
      "exact": 0,
      "teacher_exact": 0.666667
    },
    "random_recipient/random8": {
      "exact": 0.835938,
      "teacher_exact": 0.835938
    },
    "random_recipient/random12": {
      "exact": 0.903646,
      "teacher_exact": 0.903646
    },
    "random_recipient/random16": {
      "exact": 0.960938,
      "teacher_exact": 0.960938
    },
    "random_recipient/chain32": {
      "exact": 0,
      "teacher_exact": 0
    },
    "endpoint/random8": {
      "exact": 0.997396,
      "teacher_exact": 1
    },
    "endpoint/random12": {
      "exact": 1,
      "teacher_exact": 1
    },
    "endpoint/random16": {
      "exact": 1,
      "teacher_exact": 1
    },
    "endpoint/chain32": {
      "exact": 0,
      "teacher_exact": 0.333333
    },
    "early/random8": {
      "exact": 0.997396,
      "teacher_exact": 1
    },
    "early/random12": {
      "exact": 1,
      "teacher_exact": 1
    },
    "early/random16": {
      "exact": 1,
      "teacher_exact": 1
    },
    "early/chain32": {
      "exact": 0.333333,
      "teacher_exact": 0
    },
    "trajectory/random8": {
      "exact": 0.997396,
      "teacher_exact": 1
    },
    "trajectory/random12": {
      "exact": 1,
      "teacher_exact": 1
    },
    "trajectory/random16": {
      "exact": 1,
      "teacher_exact": 1
    },
    "trajectory/chain32": {
      "exact": 0,
      "teacher_exact": 0.333333
    },
    "shuffled/random8": {
      "exact": 1,
      "teacher_exact": 0.997396
    },
    "shuffled/random12": {
      "exact": 1,
      "teacher_exact": 1
    },
    "shuffled/random16": {
      "exact": 1,
      "teacher_exact": 1
    },
    "shuffled/chain32": {
      "exact": 1,
      "teacher_exact": 0
    }
  },
  "acquisition": {
    "teacher/4/random8": {
      "nmse": 0.0040255,
      "mse": 0.00139725
    },
    "teacher/4/random12": {
      "nmse": 0.00820043,
      "mse": 0.00189886
    },
    "teacher/4/random16": {
      "nmse": 0.0251421,
      "mse": 0.00354589
    },
    "teacher/4/chain32": {
      "nmse": 0.0189748,
      "mse": 0.00603153
    },
    "teacher/16/random8": {
      "nmse": 0.0000869644,
      "mse": 0.0000301217
    },
    "teacher/16/random12": {
      "nmse": 0.00247942,
      "mse": 0.000565859
    },
    "teacher/16/random16": {
      "nmse": 0.00976074,
      "mse": 0.00142534
    },
    "teacher/16/chain32": {
      "nmse": 0.00909428,
      "mse": 0.00289081
    },
    "teacher/64/random8": {
      "nmse": 0.0000266552,
      "mse": 0.00000949506
    },
    "teacher/64/random12": {
      "nmse": 0.00208824,
      "mse": 0.000477877
    },
    "teacher/64/random16": {
      "nmse": 0.00802366,
      "mse": 0.00118713
    },
    "teacher/64/chain32": {
      "nmse": 0.0108027,
      "mse": 0.00343386
    },
    "final_logit/4/random8": {
      "nmse": 0.0315188,
      "mse": 0.0110347
    },
    "final_logit/4/random12": {
      "nmse": 0.0375078,
      "mse": 0.0086614
    },
    "final_logit/4/random16": {
      "nmse": 0.0770588,
      "mse": 0.0117113
    },
    "final_logit/4/chain32": {
      "nmse": 0.265303,
      "mse": 0.084332
    },
    "final_logit/16/random8": {
      "nmse": 0.0276727,
      "mse": 0.00968665
    },
    "final_logit/16/random12": {
      "nmse": 0.0371552,
      "mse": 0.00858907
    },
    "final_logit/16/random16": {
      "nmse": 0.0899483,
      "mse": 0.0126466
    },
    "final_logit/16/chain32": {
      "nmse": 0.250517,
      "mse": 0.0796322
    },
    "final_logit/64/random8": {
      "nmse": 0.0269425,
      "mse": 0.00943264
    },
    "final_logit/64/random12": {
      "nmse": 0.0375098,
      "mse": 0.00867675
    },
    "final_logit/64/random16": {
      "nmse": 0.0956914,
      "mse": 0.012939
    },
    "final_logit/64/chain32": {
      "nmse": 0.249225,
      "mse": 0.0792215
    },
    "structure/4/random8": {
      "nmse": 0.34979,
      "mse": 0.122573
    },
    "structure/4/random12": {
      "nmse": 0.456736,
      "mse": 0.10595
    },
    "structure/4/random16": {
      "nmse": 0.627117,
      "mse": 0.0935407
    },
    "structure/4/chain32": {
      "nmse": 0.383237,
      "mse": 0.12182
    },
    "structure/16/random8": {
      "nmse": 0.228977,
      "mse": 0.0807852
    },
    "structure/16/random12": {
      "nmse": 0.399305,
      "mse": 0.0916997
    },
    "structure/16/random16": {
      "nmse": 0.879265,
      "mse": 0.11912
    },
    "structure/16/chain32": {
      "nmse": 0.489215,
      "mse": 0.155507
    },
    "structure/64/random8": {
      "nmse": 0.222946,
      "mse": 0.0787197
    },
    "structure/64/random12": {
      "nmse": 0.409036,
      "mse": 0.0942885
    },
    "structure/64/random16": {
      "nmse": 0.860742,
      "mse": 0.120618
    },
    "structure/64/chain32": {
      "nmse": 0.461695,
      "mse": 0.14676
    },
    "random_recipient/4/random8": {
      "nmse": 0.00974701,
      "mse": 0.00346455
    },
    "random_recipient/4/random12": {
      "nmse": 0.0192167,
      "mse": 0.00463045
    },
    "random_recipient/4/random16": {
      "nmse": 0.0389327,
      "mse": 0.00528604
    },
    "random_recipient/4/chain32": {
      "nmse": 0.130409,
      "mse": 0.0414531
    },
    "random_recipient/16/random8": {
      "nmse": 0.00372318,
      "mse": 0.00130646
    },
    "random_recipient/16/random12": {
      "nmse": 0.015729,
      "mse": 0.00380702
    },
    "random_recipient/16/random16": {
      "nmse": 0.0619217,
      "mse": 0.00793471
    },
    "random_recipient/16/chain32": {
      "nmse": 0.157542,
      "mse": 0.050078
    },
    "random_recipient/64/random8": {
      "nmse": 0.002678,
      "mse": 0.000926015
    },
    "random_recipient/64/random12": {
      "nmse": 0.0240436,
      "mse": 0.00586216
    },
    "random_recipient/64/random16": {
      "nmse": 0.116694,
      "mse": 0.0148307
    },
    "random_recipient/64/chain32": {
      "nmse": 0.202202,
      "mse": 0.0642741
    },
    "endpoint/4/random8": {
      "nmse": 0.00541012,
      "mse": 0.00188099
    },
    "endpoint/4/random12": {
      "nmse": 0.0111005,
      "mse": 0.0025935
    },
    "endpoint/4/random16": {
      "nmse": 0.0295684,
      "mse": 0.00409521
    },
    "endpoint/4/chain32": {
      "nmse": 0.0268666,
      "mse": 0.00854012
    },
    "endpoint/16/random8": {
      "nmse": 0.0000967973,
      "mse": 0.0000340834
    },
    "endpoint/16/random12": {
      "nmse": 0.00270511,
      "mse": 0.000615527
    },
    "endpoint/16/random16": {
      "nmse": 0.0109708,
      "mse": 0.00155387
    },
    "endpoint/16/chain32": {
      "nmse": 0.00976899,
      "mse": 0.00310528
    },
    "endpoint/64/random8": {
      "nmse": 0.0000348377,
      "mse": 0.0000125783
    },
    "endpoint/64/random12": {
      "nmse": 0.00235724,
      "mse": 0.000539147
    },
    "endpoint/64/random16": {
      "nmse": 0.00958051,
      "mse": 0.00135629
    },
    "endpoint/64/chain32": {
      "nmse": 0.0104892,
      "mse": 0.00333423
    },
    "early/4/random8": {
      "nmse": 0.00919113,
      "mse": 0.00312602
    },
    "early/4/random12": {
      "nmse": 0.0174244,
      "mse": 0.00402365
    },
    "early/4/random16": {
      "nmse": 0.0398463,
      "mse": 0.00541401
    },
    "early/4/chain32": {
      "nmse": 0.113514,
      "mse": 0.0360828
    },
    "early/16/random8": {
      "nmse": 0.000143337,
      "mse": 0.0000486486
    },
    "early/16/random12": {
      "nmse": 0.00276711,
      "mse": 0.000629938
    },
    "early/16/random16": {
      "nmse": 0.0107199,
      "mse": 0.00156942
    },
    "early/16/chain32": {
      "nmse": 0.0588367,
      "mse": 0.0187025
    },
    "early/64/random8": {
      "nmse": 0.0000314988,
      "mse": 0.0000109956
    },
    "early/64/random12": {
      "nmse": 0.00232182,
      "mse": 0.000529828
    },
    "early/64/random16": {
      "nmse": 0.00897729,
      "mse": 0.00131997
    },
    "early/64/chain32": {
      "nmse": 0.0517564,
      "mse": 0.0164519
    },
    "trajectory/4/random8": {
      "nmse": 0.00419241,
      "mse": 0.00145437
    },
    "trajectory/4/random12": {
      "nmse": 0.00837575,
      "mse": 0.00194096
    },
    "trajectory/4/random16": {
      "nmse": 0.0252194,
      "mse": 0.00354965
    },
    "trajectory/4/chain32": {
      "nmse": 0.0213806,
      "mse": 0.00679628
    },
    "trajectory/16/random8": {
      "nmse": 0.0000868404,
      "mse": 0.0000299709
    },
    "trajectory/16/random12": {
      "nmse": 0.00243887,
      "mse": 0.000558086
    },
    "trajectory/16/random16": {
      "nmse": 0.00969297,
      "mse": 0.00140693
    },
    "trajectory/16/chain32": {
      "nmse": 0.00776252,
      "mse": 0.00246748
    },
    "trajectory/64/random8": {
      "nmse": 0.0000247504,
      "mse": 0.00000881112
    },
    "trajectory/64/random12": {
      "nmse": 0.00203587,
      "mse": 0.000467722
    },
    "trajectory/64/random16": {
      "nmse": 0.00795926,
      "mse": 0.00116849
    },
    "trajectory/64/chain32": {
      "nmse": 0.00904334,
      "mse": 0.00287462
    },
    "shuffled/4/random8": {
      "nmse": 0.0313997,
      "mse": 0.0111055
    },
    "shuffled/4/random12": {
      "nmse": 0.0457012,
      "mse": 0.0108183
    },
    "shuffled/4/random16": {
      "nmse": 0.0902531,
      "mse": 0.012112
    },
    "shuffled/4/chain32": {
      "nmse": 0.219317,
      "mse": 0.0697144
    },
    "shuffled/16/random8": {
      "nmse": 0.00731953,
      "mse": 0.0026242
    },
    "shuffled/16/random12": {
      "nmse": 0.0125905,
      "mse": 0.00290923
    },
    "shuffled/16/random16": {
      "nmse": 0.0348588,
      "mse": 0.00485781
    },
    "shuffled/16/chain32": {
      "nmse": 0.134791,
      "mse": 0.0428463
    },
    "shuffled/64/random8": {
      "nmse": 0.00530296,
      "mse": 0.00188545
    },
    "shuffled/64/random12": {
      "nmse": 0.0110546,
      "mse": 0.00255572
    },
    "shuffled/64/random16": {
      "nmse": 0.030529,
      "mse": 0.00453765
    },
    "shuffled/64/chain32": {
      "nmse": 0.115994,
      "mse": 0.0368712
    }
  }
}
```
