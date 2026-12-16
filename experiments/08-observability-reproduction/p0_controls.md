# P0 synthetic qualification: context program inference and pretrained recomputation

Five seeds; independent CPU controls, not the original ContextRNN Experiment B or the released causal audit's teachers. Run `node experiments/08-observability-reproduction/p0_controls.js`. Context: a fixed known four-operation executor, eight training and four held-out two-operation ordered compositions; hidden states from synthetic teachers are orthogonally embedded into different widths, known segment boundaries are supplied. Fit nearest-neighbor operation classifier on training-task signatures, no held-out task labels. Wrong teacher, reversed segments, fixed program and endpoint enumeration controls. Endpoint enumeration receives teacher outputs and knows candidate programs; it is an intentionally strong oracle-like behavioral baseline. No HMM, trained ContextRNN, or learned teacher checkpoint; no blind segmentation claim. Context exact uses strict continuous tolerance, not the paper's angle metric.

Transport: 384 source edits, each source model gets the same edited output targets; source direct MLP predicts hidden state from edited input, transport MLP predicts hidden state from base hidden and edit identifier/value. Both train 5,000 SGD updates with 32 hidden units; input dimensions differ. Same nested target passive support, same queries and edits for all methods. Source direct frozen features fitted to target hidden states by ridge; source output alignment, random feature ridge and target-only linear controls. Transport aligns target to source and back on passive anchors and rolls out both edits autonomously. Direct arms get edited input (different inference contract). Target sign readout supplied by synthetic generator; no target edit labels. Same-function teacher uses an orthogonal embedding of an identical four-feature function; changed-function alters two features. No independently trained target network; no exact reproduction of earlier audit or real-model claim. Source nonlinear pretraining comparison is a qualification only; full matched audit remains outstanding. No Theta execution.

## Aggregates
```json
{
  "context": {
    "1/hidden_context": {
      "program_exact": 0.6,
      "execution_exact": 0.6,
      "execution_nmse": 0.242927
    },
    "1/wrong_teacher": {
      "program_exact": 0,
      "execution_exact": 0,
      "execution_nmse": 1.46461
    },
    "1/reversed_segments": {
      "program_exact": 0,
      "execution_exact": 0,
      "execution_nmse": 0.285185
    },
    "1/endpoint_enumeration": {
      "program_exact": 1,
      "execution_exact": 1,
      "execution_nmse": 0
    },
    "1/no_teacher_fixed": {
      "program_exact": 0,
      "execution_exact": 0,
      "execution_nmse": 1.58012
    },
    "1/oracle": {
      "program_exact": 1,
      "execution_exact": 1,
      "execution_nmse": 0
    },
    "4/hidden_context": {
      "program_exact": 0.75,
      "execution_exact": 0.75,
      "execution_nmse": 0.115713
    },
    "4/wrong_teacher": {
      "program_exact": 0,
      "execution_exact": 0,
      "execution_nmse": 1.17329
    },
    "4/reversed_segments": {
      "program_exact": 0,
      "execution_exact": 0,
      "execution_nmse": 0.174669
    },
    "4/endpoint_enumeration": {
      "program_exact": 1,
      "execution_exact": 1,
      "execution_nmse": 0
    },
    "4/no_teacher_fixed": {
      "program_exact": 0,
      "execution_exact": 0,
      "execution_nmse": 1.58133
    },
    "4/oracle": {
      "program_exact": 1,
      "execution_exact": 1,
      "execution_nmse": 0
    },
    "16/hidden_context": {
      "program_exact": 0.85,
      "execution_exact": 0.85,
      "execution_nmse": 0.0691225
    },
    "16/wrong_teacher": {
      "program_exact": 0,
      "execution_exact": 0,
      "execution_nmse": 1.0526
    },
    "16/reversed_segments": {
      "program_exact": 0,
      "execution_exact": 0,
      "execution_nmse": 0.133342
    },
    "16/endpoint_enumeration": {
      "program_exact": 1,
      "execution_exact": 1,
      "execution_nmse": 0
    },
    "16/no_teacher_fixed": {
      "program_exact": 0,
      "execution_exact": 0,
      "execution_nmse": 1.56641
    },
    "16/oracle": {
      "program_exact": 1,
      "execution_exact": 1,
      "execution_nmse": 0
    },
    "32/hidden_context": {
      "program_exact": 0.7,
      "execution_exact": 0.7,
      "execution_nmse": 0.153989
    },
    "32/wrong_teacher": {
      "program_exact": 0,
      "execution_exact": 0,
      "execution_nmse": 0.95457
    },
    "32/reversed_segments": {
      "program_exact": 0,
      "execution_exact": 0,
      "execution_nmse": 0.205782
    },
    "32/endpoint_enumeration": {
      "program_exact": 1,
      "execution_exact": 1,
      "execution_nmse": 0
    },
    "32/no_teacher_fixed": {
      "program_exact": 0,
      "execution_exact": 0,
      "execution_nmse": 1.49907
    },
    "32/oracle": {
      "program_exact": 1,
      "execution_exact": 1,
      "execution_nmse": 0
    }
  },
  "transport": {
    "same_function/8/transport": {
      "single": 0.457292,
      "both": 0.203125,
      "nmse1": 0.31311,
      "nmse2": 0.425069
    },
    "same_function/8/source_pretrained_mlp": {
      "single": 0.534375,
      "both": 0.379167,
      "nmse1": 0.273571,
      "nmse2": 0.267129
    },
    "same_function/8/source_output_alignment": {
      "single": 0.477083,
      "both": 0.315625,
      "nmse1": 0.308795,
      "nmse2": 0.306201
    },
    "same_function/8/random_features": {
      "single": 0.529167,
      "both": 0.369792,
      "nmse1": 0.210019,
      "nmse2": 0.198874
    },
    "same_function/8/target_linear": {
      "single": 0.433333,
      "both": 0.291667,
      "nmse1": 0.483127,
      "nmse2": 0.466839
    },
    "same_function/16/transport": {
      "single": 0.458333,
      "both": 0.202083,
      "nmse1": 0.31231,
      "nmse2": 0.425655
    },
    "same_function/16/source_pretrained_mlp": {
      "single": 0.698958,
      "both": 0.536458,
      "nmse1": 0.116391,
      "nmse2": 0.122719
    },
    "same_function/16/source_output_alignment": {
      "single": 0.567708,
      "both": 0.38125,
      "nmse1": 0.185943,
      "nmse2": 0.194652
    },
    "same_function/16/random_features": {
      "single": 0.727083,
      "both": 0.589583,
      "nmse1": 0.0958131,
      "nmse2": 0.101308
    },
    "same_function/16/target_linear": {
      "single": 0.439583,
      "both": 0.273958,
      "nmse1": 0.264469,
      "nmse2": 0.276758
    },
    "same_function/32/transport": {
      "single": 0.457292,
      "both": 0.202083,
      "nmse1": 0.312333,
      "nmse2": 0.425751
    },
    "same_function/32/source_pretrained_mlp": {
      "single": 0.7375,
      "both": 0.577083,
      "nmse1": 0.0672016,
      "nmse2": 0.0678638
    },
    "same_function/32/source_output_alignment": {
      "single": 0.623958,
      "both": 0.419792,
      "nmse1": 0.136903,
      "nmse2": 0.142129
    },
    "same_function/32/random_features": {
      "single": 0.860417,
      "both": 0.770833,
      "nmse1": 0.0220976,
      "nmse2": 0.0238875
    },
    "same_function/32/target_linear": {
      "single": 0.517708,
      "both": 0.309375,
      "nmse1": 0.224044,
      "nmse2": 0.234753
    },
    "same_function/64/transport": {
      "single": 0.457292,
      "both": 0.202083,
      "nmse1": 0.312354,
      "nmse2": 0.425792
    },
    "same_function/64/source_pretrained_mlp": {
      "single": 0.785417,
      "both": 0.654167,
      "nmse1": 0.0411009,
      "nmse2": 0.0389628
    },
    "same_function/64/source_output_alignment": {
      "single": 0.660417,
      "both": 0.472917,
      "nmse1": 0.122222,
      "nmse2": 0.123814
    },
    "same_function/64/random_features": {
      "single": 0.908333,
      "both": 0.848958,
      "nmse1": 0.0105623,
      "nmse2": 0.0110112
    },
    "same_function/64/target_linear": {
      "single": 0.536458,
      "both": 0.31875,
      "nmse1": 0.21433,
      "nmse2": 0.220352
    },
    "same_function/128/transport": {
      "single": 0.457292,
      "both": 0.202083,
      "nmse1": 0.312367,
      "nmse2": 0.425812
    },
    "same_function/128/source_pretrained_mlp": {
      "single": 0.84375,
      "both": 0.725,
      "nmse1": 0.0265447,
      "nmse2": 0.0255631
    },
    "same_function/128/source_output_alignment": {
      "single": 0.696875,
      "both": 0.514583,
      "nmse1": 0.105106,
      "nmse2": 0.104905
    },
    "same_function/128/random_features": {
      "single": 0.919792,
      "both": 0.861458,
      "nmse1": 0.00555244,
      "nmse2": 0.00585318
    },
    "same_function/128/target_linear": {
      "single": 0.557292,
      "both": 0.336458,
      "nmse1": 0.203634,
      "nmse2": 0.209394
    },
    "changed_function/8/transport": {
      "single": 0.383333,
      "both": 0.164583,
      "nmse1": 0.338316,
      "nmse2": 0.446226
    },
    "changed_function/8/source_pretrained_mlp": {
      "single": 0.497917,
      "both": 0.334375,
      "nmse1": 0.282215,
      "nmse2": 0.274615
    },
    "changed_function/8/source_output_alignment": {
      "single": 0.440625,
      "both": 0.2875,
      "nmse1": 0.327857,
      "nmse2": 0.316069
    },
    "changed_function/8/random_features": {
      "single": 0.589583,
      "both": 0.430208,
      "nmse1": 0.189228,
      "nmse2": 0.17276
    },
    "changed_function/8/target_linear": {
      "single": 0.365625,
      "both": 0.205208,
      "nmse1": 0.436051,
      "nmse2": 0.426907
    },
    "changed_function/16/transport": {
      "single": 0.389583,
      "both": 0.157292,
      "nmse1": 0.327493,
      "nmse2": 0.436112
    },
    "changed_function/16/source_pretrained_mlp": {
      "single": 0.579167,
      "both": 0.421875,
      "nmse1": 0.137877,
      "nmse2": 0.144198
    },
    "changed_function/16/source_output_alignment": {
      "single": 0.497917,
      "both": 0.336458,
      "nmse1": 0.200056,
      "nmse2": 0.201968
    },
    "changed_function/16/random_features": {
      "single": 0.708333,
      "both": 0.579167,
      "nmse1": 0.0974108,
      "nmse2": 0.0994508
    },
    "changed_function/16/target_linear": {
      "single": 0.425,
      "both": 0.267708,
      "nmse1": 0.254283,
      "nmse2": 0.264453
    },
    "changed_function/32/transport": {
      "single": 0.394792,
      "both": 0.160417,
      "nmse1": 0.324361,
      "nmse2": 0.433773
    },
    "changed_function/32/source_pretrained_mlp": {
      "single": 0.683333,
      "both": 0.54375,
      "nmse1": 0.0732688,
      "nmse2": 0.0701565
    },
    "changed_function/32/source_output_alignment": {
      "single": 0.53125,
      "both": 0.370833,
      "nmse1": 0.148305,
      "nmse2": 0.149282
    },
    "changed_function/32/random_features": {
      "single": 0.877083,
      "both": 0.788542,
      "nmse1": 0.0245466,
      "nmse2": 0.0247467
    },
    "changed_function/32/target_linear": {
      "single": 0.440625,
      "both": 0.272917,
      "nmse1": 0.223195,
      "nmse2": 0.231177
    },
    "changed_function/64/transport": {
      "single": 0.414583,
      "both": 0.172917,
      "nmse1": 0.322219,
      "nmse2": 0.432986
    },
    "changed_function/64/source_pretrained_mlp": {
      "single": 0.763542,
      "both": 0.642708,
      "nmse1": 0.0470656,
      "nmse2": 0.0426185
    },
    "changed_function/64/source_output_alignment": {
      "single": 0.59375,
      "both": 0.419792,
      "nmse1": 0.128612,
      "nmse2": 0.127589
    },
    "changed_function/64/random_features": {
      "single": 0.914583,
      "both": 0.842708,
      "nmse1": 0.0128702,
      "nmse2": 0.0143357
    },
    "changed_function/64/target_linear": {
      "single": 0.455208,
      "both": 0.285417,
      "nmse1": 0.208991,
      "nmse2": 0.212032
    },
    "changed_function/128/transport": {
      "single": 0.422917,
      "both": 0.177083,
      "nmse1": 0.321289,
      "nmse2": 0.431192
    },
    "changed_function/128/source_pretrained_mlp": {
      "single": 0.817708,
      "both": 0.714583,
      "nmse1": 0.0339231,
      "nmse2": 0.0289784
    },
    "changed_function/128/source_output_alignment": {
      "single": 0.623958,
      "both": 0.45625,
      "nmse1": 0.110869,
      "nmse2": 0.104935
    },
    "changed_function/128/random_features": {
      "single": 0.933333,
      "both": 0.871875,
      "nmse1": 0.00680626,
      "nmse2": 0.00764218
    },
    "changed_function/128/target_linear": {
      "single": 0.469792,
      "both": 0.283333,
      "nmse1": 0.198455,
      "nmse2": 0.199409
    }
  }
}
```
