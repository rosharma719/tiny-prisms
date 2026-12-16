# E2 paired factorial: autonomous intervention-response supervision

**Status:** implementation prepared; no census results yet. Standalone pilot; legacy files/queue untouched.

All four arms receive the supplied census input and readout heads and weight-only Re-Basin alignment. They supervise decisions at every recurrent loop (early-stop access); this is not an endpoint-only or raw black-box comparison. A causal response oracle accepts an edit descriptor in common coordinates and returns teacher decisions; the recipient applies the same deterministic descriptor to its own state. It never receives the teacher's edited state. This isolates a source of leakage in the legacy causal objective. The teacher has access to its own states to implement the oracle; only the indicated targets enter the student loss.

| Arm | Natural decisions | Natural states | Edited decisions | Edited states |
|---|---|---|---|---|
| b | yes | no | no | no |
| bt | yes | yes | no | no |
| bc | yes | no | yes | no |
| btc | yes | yes | yes | yes |

Independent recipients, same initial weights, batch indices, edit descriptors, optimizer and update budget across arms. No teacher forcing in any arm. The trajectory main effect includes edited trajectory supervision when interventions are enabled; interaction is a package-level effect, not a pure test of edited state targets. Count graph-loops, scalar target elements, edit queries and training wall time separately. Equal update budgets are NOT equal information or FLOP budgets. Add matched graph-loop and scalar/byte budget comparisons before broad conclusions. Scalar counts include repeated queries, not unique evidence or entropy. Decision targets are hard readouts. Weight alignment and borrowed heads are privileged common side information.

Evaluate ordinary exactness/teacher agreement, legacy conditional continuation (teacher-state start, for comparison only), autonomous edited continuation, per-family numerator and denominator, trajectory error, and 32-node teacher agreement. Held-out edit families follow the existing census split. Qualification/ground truth panels from teacher-sizes.json must be joined before interpretation. Report paired contrasts per network/seed on the common evaluation set, retaining all failures. Null if zero relevant edited decisions; do not call this a failed score. Existing legacy evaluate uses its original pooling convention.

Smoke test:
```bash
python -m unittest atlas.codec.test_factorial
```

First run (two held-out algorithms, seed zero, independent block):
```bash
python -m atlas.codec.factorial --nets census/bellman_ford/seed0 census/dfs/seed0 \
  --seeds 0 --steps 1000 --batch 8 --evidence 128 --tag e2-pilot
```
Output: runs/codec/factorial-e2-pilot, each network/seed/arm with curve and latest checkpoint; refuses to overwrite an existing run directory. No automated resume; preserve artifacts before shutdown. Expand to three recipient seeds and more qualified teachers only after verifying runtime and contrasts. Do not launch into the frozen queue. Existing pretrained shared executor comparison is a later stage: train all four priors under the revised objective, then use the same evidence arms in acquisition (and a crossed pretraining/acquisition design if needed). A new-task readout and novel operator acquisition are distinct tests and not implemented here. True black-box input interventions require a separate graph-edit protocol; this is a shared-coordinate internal-edit oracle, not ordinary input-output access.

Next: E6 independent novel operator acquisition, with support-only selection and evaluation on held-out operands and compositions. Compare direct system identification, behavioral meta-learning, teacher outputs/early stops, hidden functions, derivatives and intervention oracle. First qualify full-data uncompressed feature coverage, then few-shot acquisition, then consolidation. For source-task diversity vary readout spectrum at fixed total inputs AND measure scalar evidence, teacher execution cost, and target diversity. Do not use test-family labels to route. No new literature verification or Theta benchmarking in this implementation.
