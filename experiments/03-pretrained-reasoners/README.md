# 03 · Pretrained reasoners

This phase moves to released checkpoints and executable external benchmarks. The ARC reports track known training exposure and distinguish complete generated answers from teacher-forced scores or recognition.

| Experiment | Method | Result |
| --- | --- | --- |
| [Donor replay and provenance](donor-replay.md) | Verify released weights and run native frozen inference, recurrent hooks, and Theta reconstruction on local hardware | The donor replay worked locally. Archive checks found the public ARC-AGI-2 evaluation families in the mdlARC training materials. |
| [mdlARC to SmolLM2](smollm2-transfer.md) | Compare recurrent-state alignment, distillation, direct LoRA, and a random donor | The trained-donor and direct LoRA arms both scored 0/43 exact in the recipient transfer pilot. |
| [Recipient qualification and recurrence](recipient-and-recurrence.md) | Separate fitting-set memorization from recognition and held-out generation, then patch recurrent states under edited demonstrations | LoRA reached 31/32 fitting examples. Held-out generation remained limited, while donor trajectory edits affected predictions. |
| [Language-native induction and causal rule transfer](language-induction.md) | Test procedural adaptation and compatible checkpoint deltas, and vary donor rule and answer independently in an ARC factorial | Induction fell below qualification. A late full-state patch partially switched the donor rule on the selected factorial. |
| [Causal rule representations](causal-rule-alignment.md) | Replay the factorial and test a learned subspace on fresh scenes and withheld families | The alignment cleared the panel-selection gate. The withheld families established a boundary on generalization. |
| [Rule acquisition from evidence](rule-acquisition.md) | Change informative evidence at fixed context length and compare ACE and DAS gains against matched controls | Interventions affected the use of decisive rotation evidence. ACE and DAS showed no reproducible acquisition advantage on the tested endpoints. |
