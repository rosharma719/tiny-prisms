"""CPU contract test: no census artifacts required. Run python -m unittest atlas.codec.test_factorial."""
import unittest
from types import SimpleNamespace
import torch
from atlas.codec.factorial import factorial_loss, ARMS


class TestFactorial(unittest.TestCase):
    def test_independent_edits_and_supervision_counts(self):
        teacher = SimpleNamespace(blk={"w": torch.tensor(2.)}, head={}, outputs=[("y", "nmask")])
        x = {"m": torch.ones(2, 1)}
        edit_inputs = []
        def step(blk, z, m):
            return z * blk["w"]
        def run(blk, head, outputs, x, z=None, loops=3):
            states = [torch.ones(2, 1) if z is None else z]
            for _ in range(loops):
                states.append(step(blk, states[-1], x["m"]))
            return {"y": torch.stack(states[1:], dim=1)}, states
        def edit(z, rng, kind):
            edit_inputs.append(z.detach().clone())
            return z + int(rng.integers(1, 5))
        def decision(head, outputs, z, targets):
            return (z-targets["y"]).square().mean()
        for arm, (states, causal) in ARMS.items():
            with self.subTest(arm=arm):
                edit_inputs.clear()
                w = torch.tensor(1., requires_grad=True)
                stats = {}
                loss = factorial_loss(teacher, {"w": w}, x, arm, "shift@1", 23,
                                      run=run, step=step, edit=edit, decision=decision,
                                      loops=3, stats=stats)
                loss.backward()
                self.assertTrue(torch.isfinite(w.grad))
                self.assertEqual(stats["decision_elements"], 10 if causal else 6)
                self.assertEqual(stats["state_elements"], (10 if causal else 6) if states else 0)
                self.assertEqual(stats["graph_loops"], 20 if causal else 12)
                self.assertEqual(len(edit_inputs), 2 if causal else 0)
                if causal:
                    self.assertTrue(torch.equal(edit_inputs[0], torch.full((2, 1), 2.)))
                    self.assertTrue(torch.equal(edit_inputs[1], torch.ones(2, 1)))


if __name__ == "__main__":
    unittest.main()
