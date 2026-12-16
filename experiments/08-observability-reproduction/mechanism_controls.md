# Mechanism geometry and identifiability controls

Three independent seeds; new synthetic measurements, not exact replications of source decimals. Categorical test: 18 rotated coordinates, six cyclic binary coordinates and twelve high-variance nuisance coordinates. Six-dimensional PCA, output plus PCA, and finite-horizon output projection. Future-output basis uses white-box transition powers, never future test outputs. All three use independently fitted autonomous linear transitions; held-out CKA, sign accuracy, whole 12-step trajectory accuracy. Passive ambiguity: two mechanisms are exactly identical on the observation manifold but respond differently off it; full paired states fit by ridge, with and without edited examples. Horizon test is an analytic relative gain perturbation. Shared geometry: four 2D linear mechanism families, rotated donor and recipient realizations; three families in training, fourth held out. Raw basis is orthonormal with randomized sign of hidden coordinate; W is the output-signature basis computed from the native transition. Family and global shared decoders compared to an eight-example local fit. W is a privileged coordinate alignment diagnostic, not blind learned geometry or cross-architecture evidence. These controls do not establish universal statements about JEPA, Theta, or arbitrary neural models.

Run `node experiments/08-observability-reproduction/mechanism_controls.js` to regenerate. Raw records in mechanism_controls.json.

```json
{
  "categorical": {
    "pca": {
      "cka": 0.712913253566577,
      "behavior": 0.49722222222222223,
      "trajectory": 0.013333333333333334
    },
    "current_output_plus_pca": {
      "cka": 0.6358142444853185,
      "behavior": 0.5333333333333333,
      "trajectory": 0.011666666666666667
    },
    "future_output": {
      "cka": 0.04682069531987713,
      "behavior": 1,
      "trajectory": 1
    }
  },
  "ambiguity": {
    "1": {
      "passive_train": 1.0004560852081407e-16,
      "passive_edit": 0.6642991772067263,
      "intervention_edit": 6.98835941756826e-17
    },
    "-1": {
      "passive_train": 1.0004560852081407e-16,
      "passive_edit": 0.6627471468445912,
      "intervention_edit": 7.612955891288206e-17
    }
  },
  "geometry": {
    "false/raw/global": {
      "nmse": 0.9478745410048499
    },
    "false/raw/local": {
      "nmse": 7.976551871303736e-14
    },
    "false/raw/family": {
      "nmse": 1.1905780288485077
    },
    "true/raw/global": {
      "nmse": 0.716584618738832
    },
    "true/raw/local": {
      "nmse": 1.7854337218116365e-13
    },
    "false/W/global": {
      "nmse": 0.03357380513317646
    },
    "false/W/local": {
      "nmse": 1.8651217167241103e-12
    },
    "false/W/family": {
      "nmse": 6.462169253637602e-16
    },
    "true/W/global": {
      "nmse": 0.1261599380543775
    },
    "true/W/local": {
      "nmse": 8.272455023635674e-12
    }
  },
  "horizon": {
    "0.8/1": {
      "nmse": 0.00003906250000000111
    },
    "0.8/6": {
      "nmse": 0.0014509123401028046
    },
    "0.8/24": {
      "nmse": 0.02601511510832045
    },
    "0.8/64": {
      "nmse": 0.2400694306675899
    },
    "0.98/1": {
      "nmse": 0.000026030820491461384
    },
    "0.98/6": {
      "nmse": 0.0009613331918472704
    },
    "0.98/24": {
      "nmse": 0.01687651552026364
    },
    "0.98/64": {
      "nmse": 0.14822532936143257
    },
    "1.02/1": {
      "nmse": 0.000024029219530949463
    },
    "1.02/6": {
      "nmse": 0.0008865248687836492
    },
    "1.02/24": {
      "nmse": 0.015506173939273662
    },
    "1.02/64": {
      "nmse": 0.13503092620349194
    },
    "1.1/1": {
      "nmse": 0.000020661157024792136
    },
    "1.1/6": {
      "nmse": 0.0007609062583577832
    },
    "1.1/24": {
      "nmse": 0.013222261028702892
    },
    "1.1/64": {
      "nmse": 0.11340833743176452
    }
  }
}
```
