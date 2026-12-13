# 05 · ARC-to-language graft

**Status:** The local pilot and representation audit are complete. Confirmatory held-out evaluation is open.

- [Pilot results and reproduction](pilot.md) covers the Looped mdlARC replay, the Qwen3-0.6B graft, direct LoRA, distillation, a randomized core, a newly trained recurrent module, and solver delegation. The original solver solved 7/10 paired cases. The graft solved 0/10, including after the decode budget increased.
- [Representation and decoding audit](representation-audit.md) compares pooled and structured native states, the native autoregressive suffix, and frozen Qwen's ability to reproduce a supplied correct grid.
- [Native decoding and output qualification](native-decoding-audit.md) verifies the native post-loop readout, tests structured copying on pilot and random grids, and checks a stepwise cursor for scheduled donor access.
- [Evaluation protocol](protocol.md) defines what a capability claim would require, how to qualify the data split, and how to compare compute and retention.

The pilot uses exposed public ARC-AGI-2 items for reproduction and screened ARC-Mini families for a separate diagnostic. A defensible held-out ARC-AGI-2 panel is still needed for a headline result.
