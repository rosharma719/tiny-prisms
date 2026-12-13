# 05 · ARC-to-language graft

**Status:** The local pilot is complete. Confirmatory held-out evaluation is open.

- [Pilot results and reproduction](pilot.md) covers the Looped mdlARC replay, the Qwen3-0.6B graft, direct LoRA, distillation, a randomized core, a newly trained recurrent module, and solver delegation. The original solver solved 7/10 paired cases. The graft solved 0/10, including after the decode budget increased.
- [Evaluation protocol](protocol.md) defines what a capability claim would require, how to qualify the data split, and how to compare compute and retention.

The pilot uses exposed public ARC-AGI-2 items for reproduction and screened ARC-Mini families for a separate diagnostic. A defensible held-out ARC-AGI-2 panel is still needed for a headline result.
