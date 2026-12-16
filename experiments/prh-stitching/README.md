# PRH stitching: objective grid and JEPA variants

Raw logs: `results/grid/` (four objectives × MLP/transformer) and `results/variants/` (four single-change JEPA variants).
Each run trains 15,000 steps, seed 0. `own_kN` is accuracy of the model's own decoder after N latent steps.
`pred8 erank` is the effective rank of predicted states after 8 steps (encoder erank ≈ 240).

## Objective grid (own decoder accuracy)

| arch | objective | k1 | k4 | k8 |
|---|---|---|---|---|
| mlp | rollout | 1.000 | 0.915 | 0.740 |
| mlp | hybrid | 1.000 | 0.945 | 0.629 |
| mlp | contrastive | 0.857 | 0.740 | 0.488 |
| mlp | jepa | 0.473 | 0.455 | 0.345 |
| transformer | rollout | 1.000 | 0.973 | 0.712 |
| transformer | contrastive | 1.000 | 0.991 | 0.966 |
| transformer | hybrid | 1.000 | 0.307 | 0.066 |
| transformer | jepa | 0.750 | 0.218 | 0.229 |

## JEPA single-change variants

| arch | variant | k1 | k4 | k8 | pred8 erank |
|---|---|---|---|---|---|
| mlp | jepa (baseline) | 0.473 | 0.455 | 0.345 | 44 |
| mlp | predvar | 0.548 | 0.386 | 0.075 | 199.6 |
| mlp | nce | 0.671 | 0.666 | 0.267 | 95.7 |
| mlp | multihorizon | 0.639 | 0.530 | 0.165 | 53.8 |
| mlp | whiten | 0.017 | 0.021 | 0.014 | 5.0 |
| transformer | jepa (baseline) | 0.750 | 0.218 | 0.229 | 38.7 |
| transformer | predvar | 0.326 | 0.015 | 0.002 | 173.0 |
| transformer | nce | 0.858 | 0.810 | 0.647 | 58.4 |
| transformer | multihorizon | 0.982 | 0.509 | 0.402 | 68.2 |
| transformer | whiten | 0.013 | 0.021 | 0.014 | 3.7 |

Reading:
- Raising predicted-state rank is not the fix. predvar recovers rank (≈200 vs 44) and has the worst long-horizon accuracy of the non-collapsed variants.
- whiten collapses outright.
- For scale: the best models have low rank. Transformer-contrastive (k8 0.966) has encoder erank 48 and pred8 erank 31; rollout models sit at 18–39. The JEPA encoders are the outliers at erank ≈240.
- The negative-sampling variant (nce) is the best JEPA change on both architectures (transformer k8 0.23 → 0.65), but it is still below plain contrastive (0.97) and rollout (0.71).
- Diagnosis per operation is in `results/variants/diagnose.log`: encoders stay fully sufficient (linear probe ≈1.0) in every variant except transformer-whiten's encoder rank (63). So the failure is in the predictor/readout, not in what the encoder keeps.
