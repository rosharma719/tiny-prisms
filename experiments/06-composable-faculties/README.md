# 06 · Composable faculties

**Status:** Protocol written. Nothing has run.

The ARC graft never showed puzzle-specific transfer. This phase tests a narrower thesis: learned faculties may be reusable only when the architecture and training objective make them so. It moves from transferring answers to transferring operations, and it starts from established benchmarks and released networks with known computational content: CLRS-30 and CLRS-Text, the Cold Attention CLRS zoo, Theta-200M, MetaOthello, ARC-TGI, ARC-Steps, TRM and Continual-ARC.

- [Protocol](protocol.md) fixes the stages, splits, controls and decision rules. It starts with a weight-space census: can Theta embeddings identify which algorithm a network computes, independent of seed and block type?
- [Preservation, acquisition and transfer](research-program.md) sets out the curriculum and falsification criteria for the controlled companion experiments. [Results](../process-reconstruction/program-results.md) cover sequential acquisition, independent modules, and the representation ablations.
