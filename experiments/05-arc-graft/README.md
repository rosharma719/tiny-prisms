# 05 · ARC-to-language graft

**Status:** The local pilot, the representation and decoding audits, and the dynamic graft comparison are complete. Confirmatory held-out evaluation is open.

- [Pilot results and reproduction](pilot.md) covers the Looped mdlARC replay, the Qwen3-0.6B graft, direct LoRA, distillation, a randomized core, a newly trained recurrent module, and solver delegation. The original solver solved 7/10 paired cases. The graft solved 0/10, including after the decode budget increased.
- [Representation and decoding audit](representation-audit.md) compares pooled and structured native states, the native autoregressive suffix, and frozen Qwen's ability to reproduce a supplied correct grid.
- [Native decoding and output qualification](native-decoding-audit.md) verifies the native post-loop readout, tests structured copying on pilot and random grids, and checks a stepwise cursor for scheduled donor access.
- [Dynamic recurrent and post-coda grafts](dynamic-boundaries.md) ablates native recurrence depth by phase and compares static, open-loop, closed-loop and wrong-puzzle donor readouts at two boundaries, with an error-recovery assay. Deep prefill with shallow decoding reproduced every 6/6 grid at 92% of its estimated FLOPs. No learned graft solved a compact case; the native continuation solved 5/6.
- [Bounded graft budget, delegation, and operation codes](operation-transfer.md) explains the delegation failure (demonstrations in context override the supplied grid; with a bare copy prompt Qwen copied 6/6), and refits the dynamic graft up to 1,024 updates. It never fitted its own training cases, so the architecture is deprioritized. Operation codes from frozen mdlARC carry some task-specific information, about twice as much from recurrent exits as from the prelude. They neither fit their training tasks nor transfer exactly: at best 4 of 192 held-out items, against 180 with demonstrations.
- [Evaluation protocol](protocol.md) defines what a capability claim would require, how to qualify the data split, and how to compare compute and retention.

The pilot uses exposed public ARC-AGI-2 items for reproduction and screened ARC-Mini families for a separate diagnostic. A defensible held-out ARC-AGI-2 panel is still needed for a headline result.
