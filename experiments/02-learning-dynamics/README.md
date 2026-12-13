# 02 · Learning dynamics

These experiments track how models acquire reasoning abilities during training. The [preregistration record](preregistration.md) preserves the original decision rules and follow-up amendments. The reports distinguish confirmation from exploratory analyses.

| Experiment | Method | Result |
| --- | --- | --- |
| [Extended Stage 9 and Theta feasibility](extended-capacity.md) | Train proof reasoners longer, tune the narrow baseline on separate seeds, and reconstruct checkpoints through released Theta | Width 48 passed the proof gate in all three seeds at 50,000 updates. The tuned width-16 confirmation failed in all three seeds. Theta preserved part of the acquired behavior. |
| [Forecasting acquisition](acquisition-forecasting.md) | Predict capability acquisition and its timing from ordinary training signals, mechanistic features, and Theta embeddings | The modular-addition positive control failed the timing test, so timing was inconclusive. Theta did not improve forecasting under the tested protocol. |
