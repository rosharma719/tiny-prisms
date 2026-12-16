# Exact orthogonal equivariance control for conditional computational metrics

Analytic six-dimensional maps, two active nonlinear coordinates and four linearly propagated coordinates. Five seeds, 12 independent rotated validation tasks from saturating/oscillatory families, eight held-out tasks per seed per family including withheld multiplicative family. Simultaneous orthogonal transformation of input, output and query; same support and query before/after. Generic isotropic RBF KRR, fixed canonical metric, and support-conditioned metric M=(1-a)I+a*d*C^T C/tr(C^T C) with C=Y^T X. Hyperparameters (bandwidth, ridge and mix for conditional) chosen on independent validation tasks, never target queries. All use identical target observations. Exact orthogonal equivariance of generic and conditional kernels follows algebraically; numeric control measures prediction discrepancy after rotation, not merely task error. Fixed metric privileged canonical axes (intentionally not rotated). No neural teacher, pretrained encoder, learned feature bank, nonorthogonal transformations, dynamic state-dependent subspaces or autonomous rollout. This is a baseline sanity check, not replication of supplied compact model tables. Run node experiments/08-observability-reproduction/equivariance_control.js.

## Aggregates
```json
{
  "0/8/generic": {
    "original": 0.325421,
    "rotated": 0.325421,
    "equivariance_error": 9.23016e-30
  },
  "0/8/fixed": {
    "original": 0.19717,
    "rotated": 0.450105,
    "equivariance_error": 0.365572
  },
  "0/8/conditional": {
    "original": 0.339134,
    "rotated": 0.339134,
    "equivariance_error": 1.56059e-29
  },
  "0/16/generic": {
    "original": 0.138018,
    "rotated": 0.138018,
    "equivariance_error": 1.54909e-29
  },
  "0/16/fixed": {
    "original": 0.107069,
    "rotated": 0.241229,
    "equivariance_error": 0.19891
  },
  "0/16/conditional": {
    "original": 0.139586,
    "rotated": 0.139586,
    "equivariance_error": 1.86076e-29
  },
  "0/32/generic": {
    "original": 0.0769723,
    "rotated": 0.0769723,
    "equivariance_error": 6.62851e-29
  },
  "0/32/fixed": {
    "original": 0.0581127,
    "rotated": 0.120204,
    "equivariance_error": 0.0889494
  },
  "0/32/conditional": {
    "original": 0.0667478,
    "rotated": 0.0667478,
    "equivariance_error": 1.16835e-28
  },
  "1/8/generic": {
    "original": 0.682071,
    "rotated": 0.682071,
    "equivariance_error": 1.22176e-29
  },
  "1/8/fixed": {
    "original": 0.529287,
    "rotated": 0.822928,
    "equivariance_error": 0.515212
  },
  "1/8/conditional": {
    "original": 0.691466,
    "rotated": 0.691466,
    "equivariance_error": 1.3978e-29
  },
  "1/16/generic": {
    "original": 0.565952,
    "rotated": 0.565952,
    "equivariance_error": 2.13453e-29
  },
  "1/16/fixed": {
    "original": 0.418402,
    "rotated": 0.6643,
    "equivariance_error": 0.383887
  },
  "1/16/conditional": {
    "original": 0.556168,
    "rotated": 0.556168,
    "equivariance_error": 1.85666e-29
  },
  "1/32/generic": {
    "original": 0.505912,
    "rotated": 0.505912,
    "equivariance_error": 1.26347e-28
  },
  "1/32/fixed": {
    "original": 0.256009,
    "rotated": 0.59932,
    "equivariance_error": 0.335044
  },
  "1/32/conditional": {
    "original": 0.451123,
    "rotated": 0.451123,
    "equivariance_error": 1.17274e-28
  },
  "2/8/generic": {
    "original": 0.662867,
    "rotated": 0.662867,
    "equivariance_error": 5.22673e-30
  },
  "2/8/fixed": {
    "original": 0.520526,
    "rotated": 0.808667,
    "equivariance_error": 0.534728
  },
  "2/8/conditional": {
    "original": 0.64098,
    "rotated": 0.64098,
    "equivariance_error": 5.06751e-30
  },
  "2/16/generic": {
    "original": 0.481226,
    "rotated": 0.481226,
    "equivariance_error": 1.94492e-29
  },
  "2/16/fixed": {
    "original": 0.258004,
    "rotated": 0.62109,
    "equivariance_error": 0.446698
  },
  "2/16/conditional": {
    "original": 0.469236,
    "rotated": 0.469236,
    "equivariance_error": 1.52493e-29
  },
  "2/32/generic": {
    "original": 0.279193,
    "rotated": 0.279193,
    "equivariance_error": 1.02667e-28
  },
  "2/32/fixed": {
    "original": 0.11474,
    "rotated": 0.424827,
    "equivariance_error": 0.340711
  },
  "2/32/conditional": {
    "original": 0.283512,
    "rotated": 0.283512,
    "equivariance_error": 9.57552e-29
  }
}
```
