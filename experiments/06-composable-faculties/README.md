# 06 · Composable faculties

**Status:** The 06A weights arm is complete and failed its gate: released Theta's pooled latents encode unit order, not function ([census](census.md)). The [revised direction](direction.md) separates identification, prediction, execution and integration. It puts learning the dynamics of computation first.

The ARC graft never showed puzzle-specific transfer. This phase tests a narrower thesis: learned faculties may be reusable only when the architecture and training objective make them so. It moves from transferring answers to transferring operations, and it starts from established benchmarks and released networks with known computational content: CLRS-30 and CLRS-Text, the Cold Attention CLRS zoo, Theta-200M, MetaOthello, ARC-TGI, ARC-Steps, TRM and Continual-ARC.

- [Revised direction](direction.md): four separate objectives and the research tracks after the census, in priority order.
- [Weight-space census](census.md): Theta retrieves 0% of same-algorithm networks against 71% for weight spectra, because a functionally identical, reordered copy of a network is as far from its original as an unrelated network. No weight representation tracks computation beyond the input interface.
- [Protocol](protocol.md) fixes the stages, splits, controls and decision rules. It starts with a weight-space census: can Theta embeddings identify which algorithm a network computes, independent of seed and block type?
- [Preservation, acquisition and transfer](research-program.md) sets out the curriculum and falsification criteria for the controlled companion experiments. [Results](../process-reconstruction/program-results.md) cover sequential acquisition, independent modules, and the representation ablations.
