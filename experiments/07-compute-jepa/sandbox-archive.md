# Sandbox experiment archive
This directory contains the sandbox's executable pilots and reports alongside the cloud Compute-JEPA work. The archived packages preserve the original source, results and logs available at export time. See each report for scope and limitations; this is not a claim that all experiments succeeded.

- [Qwen causal interface](qwen-causal-interface/README.md): standalone runner, random-model smoke results and preflight, original reproduction archive. Pretrained Qwen not run here.
- [Multimodal SADL](multimodal-sadl/README.md): three-fold pilot and [longer-budget follow-up](multimodal-sadl/long-budget/README.md).
- [Fidelity and novel-operation protocol](multimodal-sadl/fidelity-protocol.md): next major gate.
- [Modular execution](modular-execution/README.md): controlled supervision and execution comparisons, anonymous rule router and GPU runner in archive.
- [Object discovery](object-discovery/README.md): early controlled object and operation experiments.
- [Initial report](initial-pilots/research-report.docx): earlier CPU pilots.
- [Causal trajectory audit](https://github.com/rosharma719/tiny-prisms/tree/research/compute-jepa-causal-audit/experiments/07-compute-jepa/causal-trajectory-audit): separate existing research branch, full causal/recomputation controls.
- [SADL geometry and procedure pilot](sadl.md): initial regularizer and event clustering.

Artifacts and new protocol are kept on research/compute-jepa-sadl; no change to main or active cloud branch. Future sandbox experiment runs should commit source, configs, results, logs and explicit failure/blocker records to an appropriate research branch, not just export a chat attachment. Large checkpoints can be referenced by content hash and regeneration instructions instead of duplicating them.
