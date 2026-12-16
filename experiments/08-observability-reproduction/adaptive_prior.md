# Fixed-input diversity and adaptive computational priors

Five synthetic seeds, eight target operators per seed and family. Source operators are random linear combinations of four nonlinear functions. Withhold coefficients and a disjoint nonlinear feature family. Fixed 2048 source inputs across 4/16/64 operators, 512/128/32 per operator. Fit random-feature ridge on source outputs, component contributions (trajectory proxy) or prefix sums (early-stop proxy); form a rank-four feature prior from the leading eigenvectors of coefficient second moments. Same 24 random nonlinear features plus bias, fixed regularization. Extra modalities receive four scalar targets per input vs one behavioral target; fixed input count is NOT fixed scalar evidence or FLOPs. Source stage decomposition is constructed, not discovered, and no neural teacher or learned neural executor is involved. Compare linear kernel in learned features with RBF kernel. Convex blend weight determined entirely by leave-one-out predictions on the target support (fixed shrinkage .1). No query labels used for gating. Same target support, query and coefficients across population sizes and methods. Target family changes nonlinear feature map; query error normalized by target squared norm. This is a feature-prior transfer control, not operator execution or accumulation across arbitrary computation. No CLRS, Theta, continuation interventions or six-step rollout tested. Run `node experiments/08-observability-reproduction/adaptive_prior.js`.

## Aggregates
```json
{
  "4/familiar/8/kernel": {
    "error": 0.217359,
    "weight": 0
  },
  "4/familiar/8/behavior": {
    "error": 0.0606293,
    "weight": 1
  },
  "4/familiar/8/behavior_adaptive": {
    "error": 0.0983409,
    "weight": 0.794651
  },
  "4/familiar/8/trajectory": {
    "error": 0.0554852,
    "weight": 1
  },
  "4/familiar/8/trajectory_adaptive": {
    "error": 0.089365,
    "weight": 0.809493
  },
  "4/familiar/8/early": {
    "error": 0.0559971,
    "weight": 1
  },
  "4/familiar/8/early_adaptive": {
    "error": 0.089402,
    "weight": 0.811857
  },
  "4/familiar/16/kernel": {
    "error": 0.050204,
    "weight": 0
  },
  "4/familiar/16/behavior": {
    "error": 0.018962,
    "weight": 1
  },
  "4/familiar/16/behavior_adaptive": {
    "error": 0.0190645,
    "weight": 0.726054
  },
  "4/familiar/16/trajectory": {
    "error": 0.0148985,
    "weight": 1
  },
  "4/familiar/16/trajectory_adaptive": {
    "error": 0.0164617,
    "weight": 0.794317
  },
  "4/familiar/16/early": {
    "error": 0.0153661,
    "weight": 1
  },
  "4/familiar/16/early_adaptive": {
    "error": 0.0166013,
    "weight": 0.789855
  },
  "4/familiar/32/kernel": {
    "error": 0.00674677,
    "weight": 0
  },
  "4/familiar/32/behavior": {
    "error": 0.00954115,
    "weight": 1
  },
  "4/familiar/32/behavior_adaptive": {
    "error": 0.00530594,
    "weight": 0.428331
  },
  "4/familiar/32/trajectory": {
    "error": 0.00564928,
    "weight": 1
  },
  "4/familiar/32/trajectory_adaptive": {
    "error": 0.00465612,
    "weight": 0.523484
  },
  "4/familiar/32/early": {
    "error": 0.0057074,
    "weight": 1
  },
  "4/familiar/32/early_adaptive": {
    "error": 0.00469001,
    "weight": 0.520305
  },
  "4/unfamiliar/8/kernel": {
    "error": 0.538,
    "weight": 0
  },
  "4/unfamiliar/8/behavior": {
    "error": 1.58323,
    "weight": 1
  },
  "4/unfamiliar/8/behavior_adaptive": {
    "error": 0.611646,
    "weight": 0.131057
  },
  "4/unfamiliar/8/trajectory": {
    "error": 1.58282,
    "weight": 1
  },
  "4/unfamiliar/8/trajectory_adaptive": {
    "error": 0.618385,
    "weight": 0.119768
  },
  "4/unfamiliar/8/early": {
    "error": 1.58378,
    "weight": 1
  },
  "4/unfamiliar/8/early_adaptive": {
    "error": 0.625559,
    "weight": 0.13364
  },
  "4/unfamiliar/16/kernel": {
    "error": 0.213943,
    "weight": 0
  },
  "4/unfamiliar/16/behavior": {
    "error": 1.2848,
    "weight": 1
  },
  "4/unfamiliar/16/behavior_adaptive": {
    "error": 0.227728,
    "weight": 0.0185645
  },
  "4/unfamiliar/16/trajectory": {
    "error": 1.287,
    "weight": 1
  },
  "4/unfamiliar/16/trajectory_adaptive": {
    "error": 0.229233,
    "weight": 0.0184126
  },
  "4/unfamiliar/16/early": {
    "error": 1.28276,
    "weight": 1
  },
  "4/unfamiliar/16/early_adaptive": {
    "error": 0.228328,
    "weight": 0.0186378
  },
  "4/unfamiliar/32/kernel": {
    "error": 0.0329554,
    "weight": 0
  },
  "4/unfamiliar/32/behavior": {
    "error": 0.942531,
    "weight": 1
  },
  "4/unfamiliar/32/behavior_adaptive": {
    "error": 0.0333366,
    "weight": 0.00130007
  },
  "4/unfamiliar/32/trajectory": {
    "error": 0.948609,
    "weight": 1
  },
  "4/unfamiliar/32/trajectory_adaptive": {
    "error": 0.0333284,
    "weight": 0.00127605
  },
  "4/unfamiliar/32/early": {
    "error": 0.946547,
    "weight": 1
  },
  "4/unfamiliar/32/early_adaptive": {
    "error": 0.0333334,
    "weight": 0.00130481
  },
  "16/familiar/8/kernel": {
    "error": 0.217359,
    "weight": 0
  },
  "16/familiar/8/behavior": {
    "error": 0.042652,
    "weight": 1
  },
  "16/familiar/8/behavior_adaptive": {
    "error": 0.082328,
    "weight": 0.819419
  },
  "16/familiar/8/trajectory": {
    "error": 0.0418806,
    "weight": 1
  },
  "16/familiar/8/trajectory_adaptive": {
    "error": 0.0790395,
    "weight": 0.833225
  },
  "16/familiar/8/early": {
    "error": 0.0577809,
    "weight": 1
  },
  "16/familiar/8/early_adaptive": {
    "error": 0.0935492,
    "weight": 0.802561
  },
  "16/familiar/16/kernel": {
    "error": 0.050204,
    "weight": 0
  },
  "16/familiar/16/behavior": {
    "error": 0.0144898,
    "weight": 1
  },
  "16/familiar/16/behavior_adaptive": {
    "error": 0.0172619,
    "weight": 0.772433
  },
  "16/familiar/16/trajectory": {
    "error": 0.0141306,
    "weight": 1
  },
  "16/familiar/16/trajectory_adaptive": {
    "error": 0.0171871,
    "weight": 0.777543
  },
  "16/familiar/16/early": {
    "error": 0.0167065,
    "weight": 1
  },
  "16/familiar/16/early_adaptive": {
    "error": 0.0186156,
    "weight": 0.778646
  },
  "16/familiar/32/kernel": {
    "error": 0.00674677,
    "weight": 0
  },
  "16/familiar/32/behavior": {
    "error": 0.00891532,
    "weight": 1
  },
  "16/familiar/32/behavior_adaptive": {
    "error": 0.00578321,
    "weight": 0.433997
  },
  "16/familiar/32/trajectory": {
    "error": 0.00842883,
    "weight": 1
  },
  "16/familiar/32/trajectory_adaptive": {
    "error": 0.00555922,
    "weight": 0.434491
  },
  "16/familiar/32/early": {
    "error": 0.00784007,
    "weight": 1
  },
  "16/familiar/32/early_adaptive": {
    "error": 0.00539366,
    "weight": 0.44914
  },
  "16/unfamiliar/8/kernel": {
    "error": 0.538,
    "weight": 0
  },
  "16/unfamiliar/8/behavior": {
    "error": 1.60735,
    "weight": 1
  },
  "16/unfamiliar/8/behavior_adaptive": {
    "error": 0.612559,
    "weight": 0.121285
  },
  "16/unfamiliar/8/trajectory": {
    "error": 1.59008,
    "weight": 1
  },
  "16/unfamiliar/8/trajectory_adaptive": {
    "error": 0.630802,
    "weight": 0.142673
  },
  "16/unfamiliar/8/early": {
    "error": 1.57781,
    "weight": 1
  },
  "16/unfamiliar/8/early_adaptive": {
    "error": 0.612175,
    "weight": 0.117287
  },
  "16/unfamiliar/16/kernel": {
    "error": 0.213943,
    "weight": 0
  },
  "16/unfamiliar/16/behavior": {
    "error": 1.27884,
    "weight": 1
  },
  "16/unfamiliar/16/behavior_adaptive": {
    "error": 0.215296,
    "weight": 0.00375987
  },
  "16/unfamiliar/16/trajectory": {
    "error": 1.27437,
    "weight": 1
  },
  "16/unfamiliar/16/trajectory_adaptive": {
    "error": 0.222319,
    "weight": 0.0146024
  },
  "16/unfamiliar/16/early": {
    "error": 1.27163,
    "weight": 1
  },
  "16/unfamiliar/16/early_adaptive": {
    "error": 0.221826,
    "weight": 0.0133115
  },
  "16/unfamiliar/32/kernel": {
    "error": 0.0329554,
    "weight": 0
  },
  "16/unfamiliar/32/behavior": {
    "error": 0.932883,
    "weight": 1
  },
  "16/unfamiliar/32/behavior_adaptive": {
    "error": 0.0333689,
    "weight": 0.00142082
  },
  "16/unfamiliar/32/trajectory": {
    "error": 0.928818,
    "weight": 1
  },
  "16/unfamiliar/32/trajectory_adaptive": {
    "error": 0.0333613,
    "weight": 0.00139703
  },
  "16/unfamiliar/32/early": {
    "error": 0.931865,
    "weight": 1
  },
  "16/unfamiliar/32/early_adaptive": {
    "error": 0.0333636,
    "weight": 0.00141207
  },
  "64/familiar/8/kernel": {
    "error": 0.217359,
    "weight": 0
  },
  "64/familiar/8/behavior": {
    "error": 0.0634831,
    "weight": 1
  },
  "64/familiar/8/behavior_adaptive": {
    "error": 0.0991351,
    "weight": 0.803438
  },
  "64/familiar/8/trajectory": {
    "error": 0.0471671,
    "weight": 1
  },
  "64/familiar/8/trajectory_adaptive": {
    "error": 0.0877684,
    "weight": 0.806853
  },
  "64/familiar/8/early": {
    "error": 0.0627305,
    "weight": 1
  },
  "64/familiar/8/early_adaptive": {
    "error": 0.101258,
    "weight": 0.788238
  },
  "64/familiar/16/kernel": {
    "error": 0.050204,
    "weight": 0
  },
  "64/familiar/16/behavior": {
    "error": 0.0397537,
    "weight": 1
  },
  "64/familiar/16/behavior_adaptive": {
    "error": 0.0294288,
    "weight": 0.622435
  },
  "64/familiar/16/trajectory": {
    "error": 0.0253435,
    "weight": 1
  },
  "64/familiar/16/trajectory_adaptive": {
    "error": 0.0251204,
    "weight": 0.680258
  },
  "64/familiar/16/early": {
    "error": 0.0251885,
    "weight": 1
  },
  "64/familiar/16/early_adaptive": {
    "error": 0.0266688,
    "weight": 0.682539
  },
  "64/familiar/32/kernel": {
    "error": 0.00674677,
    "weight": 0
  },
  "64/familiar/32/behavior": {
    "error": 0.0270281,
    "weight": 1
  },
  "64/familiar/32/behavior_adaptive": {
    "error": 0.00666667,
    "weight": 0.256621
  },
  "64/familiar/32/trajectory": {
    "error": 0.0165129,
    "weight": 1
  },
  "64/familiar/32/trajectory_adaptive": {
    "error": 0.00644964,
    "weight": 0.274082
  },
  "64/familiar/32/early": {
    "error": 0.0148549,
    "weight": 1
  },
  "64/familiar/32/early_adaptive": {
    "error": 0.00640098,
    "weight": 0.28352
  },
  "64/unfamiliar/8/kernel": {
    "error": 0.538,
    "weight": 0
  },
  "64/unfamiliar/8/behavior": {
    "error": 1.54865,
    "weight": 1
  },
  "64/unfamiliar/8/behavior_adaptive": {
    "error": 0.615411,
    "weight": 0.140527
  },
  "64/unfamiliar/8/trajectory": {
    "error": 1.55214,
    "weight": 1
  },
  "64/unfamiliar/8/trajectory_adaptive": {
    "error": 0.622004,
    "weight": 0.144379
  },
  "64/unfamiliar/8/early": {
    "error": 1.51299,
    "weight": 1
  },
  "64/unfamiliar/8/early_adaptive": {
    "error": 0.616082,
    "weight": 0.128126
  },
  "64/unfamiliar/16/kernel": {
    "error": 0.213943,
    "weight": 0
  },
  "64/unfamiliar/16/behavior": {
    "error": 1.19951,
    "weight": 1
  },
  "64/unfamiliar/16/behavior_adaptive": {
    "error": 0.219609,
    "weight": 0.0144489
  },
  "64/unfamiliar/16/trajectory": {
    "error": 1.21753,
    "weight": 1
  },
  "64/unfamiliar/16/trajectory_adaptive": {
    "error": 0.240295,
    "weight": 0.0322624
  },
  "64/unfamiliar/16/early": {
    "error": 1.20735,
    "weight": 1
  },
  "64/unfamiliar/16/early_adaptive": {
    "error": 0.232749,
    "weight": 0.0272212
  },
  "64/unfamiliar/32/kernel": {
    "error": 0.0329554,
    "weight": 0
  },
  "64/unfamiliar/32/behavior": {
    "error": 0.884245,
    "weight": 1
  },
  "64/unfamiliar/32/behavior_adaptive": {
    "error": 0.033316,
    "weight": 0.00132471
  },
  "64/unfamiliar/32/trajectory": {
    "error": 0.88468,
    "weight": 1
  },
  "64/unfamiliar/32/trajectory_adaptive": {
    "error": 0.0333317,
    "weight": 0.00140353
  },
  "64/unfamiliar/32/early": {
    "error": 0.889786,
    "weight": 1
  },
  "64/unfamiliar/32/early_adaptive": {
    "error": 0.0333268,
    "weight": 0.00136144
  }
}
```
