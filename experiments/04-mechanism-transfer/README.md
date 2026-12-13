# 04 · Mechanism transfer

These experiments test whether a model can apply a transferred rule or update to its own inputs. The controlled experiments qualify both sides of a transfer before intervening. External replications use released implementations and report where the local setup differs.

| Experiment | Method | Result |
| --- | --- | --- |
| [Matched views and qualification](matched-views.md) | Render the same scenes as grids, executable expressions, and controlled English, then qualify specialist and language recipients | The verifier-backed benchmark supported matched causal tests. The small pretrained LM remained weak on fresh induction. |
| [Controlled causal interchange](causal-interchange.md) | Fit a spatial-to-English rule bridge and independently vary donor rule and donor answer | The bridge switched the rule in 184/184 qualified seed–case evaluations involving five familiar operations. |
| [External replication](external-replication.md) | Run released alignment, generator, adaptation, and intervention implementations | The Platonic Reasoning replay matched 42/42 ranked gallery outputs. Its ridge alignment switched the rule and answer on 62/62 qualified controlled cases. |
| [Evidence use](evidence-use.md) | Vary informative demonstrations and test pretrained recipient qualification and matched interventions | Donor-derived Qwen interventions tied ordinary inference at 82.72% area under the learning curve on the 16-case unary panel. |
| [Learning updates and native integration](update-transplantation.md) | Move a regression update operator while preserving the recipient’s own residual, and compare native rule integration with direct fitting | The operator helped the controlled recipient. The native integration did not beat direct ridge fitting. |
| [Portability, routing, and retention](portability-and-retention.md) | Vary dimension and noise, stitch update modules, sequence new capabilities, and localize evidence access in Qwen | Transplanting an update core beat training from scratch in all four dimension panels. Ordinary pretraining on the same source data beat the transplant in all four. |
