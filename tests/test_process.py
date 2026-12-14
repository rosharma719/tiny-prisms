import io

import pytest
import torch

from atlas.process.corpus import array_view, observation, selection_trace
from atlas.process.models import ARCHITECTURES, ProcessAutoencoder, Specialist, rollout
from atlas.process.neural_teacher import observe
from atlas.process.tasks import CELLS, VALUES, Lab


def test_composition_split_removes_behavioral_aliases():
    lab = Lab()
    heldout = lab.panels["heldout_composition"]
    assert set(lab.signatures(lab.train.tolist())).isdisjoint(lab.signatures(heldout.tolist()))
    assert set(heldout.flatten().tolist()) <= set(lab.train.flatten().tolist())


def test_paired_programs_share_natural_traces_but_diverge_after_the_same_edit():
    lab = Lab()
    programs = lab.pairs.flatten(0, 1)
    support, trace, edited, _ = lab.sample(
        programs, 5, 7, torch.Generator().manual_seed(1), evaluation=True, paired=True
    )
    assert torch.equal(support[::2, :, :, :2], support[1::2, :, :, :2])
    assert torch.equal(trace[::2], trace[1::2])
    assert torch.equal(edited[::2, :, 1], edited[1::2, :, 1])
    continuation = lab.suffix(programs, edited[:, :, 1], start=1)
    assert (continuation[::2] != continuation[1::2]).any(dim=-1).all()


def test_graph_specialist_can_address_one_cell_on_a_uniform_input():
    graph = ARCHITECTURES[1]
    edges, first, hidden_bias, last, output_bias = [torch.zeros(shape) for shape in graph.shapes]
    first[2 * VALUES, 0] = 2
    last[0, 1] = 2
    step = torch.cat([part.flatten() for part in (edges, first, hidden_bias, last, output_bias)])
    weights = torch.stack((step, torch.zeros_like(step), torch.zeros_like(step)))
    predicted = Specialist(graph, weights)(torch.zeros(1, CELLS, dtype=torch.long))
    assert predicted.argmax(-1).tolist() == [[[1, 0, 0, 0]] * 3]


def test_sorting_records_share_an_input_id_across_method_and_view():
    keys = [8, 6, 7]
    native = array_view(keys, [2, 1, 1])
    local, steps = selection_trace(keys)
    assert native == local == [6, 7, 8]
    assert steps[0]["array"] == keys
    inputs = {"key": keys}
    insertion = observation("clrs", "insertion_sort", "test", inputs, native, [])
    selection = observation("local", "selection_sort", "test", inputs, local, steps)
    assert insertion["input_id"] == selection["input_id"]
    with pytest.raises(ValueError, match="chain"):
        array_view(keys, [0, 1, 0])


def test_neural_observations_use_teacher_rollouts_and_edited_teacher_states():
    class RotateTeacher:
        def transition(self, _weights, state):
            return state.roll(1, dims=-2)

    first = torch.tensor([[[0, 1, 2, 3]]])
    observations = observe(
        RotateTeacher(), torch.zeros(1, 3, 1), first, torch.Generator().manual_seed(5)
    )
    before, after, edited, after_edit = observations.unbind(dim=3)
    assert torch.equal(before[:, :, 0], first)
    assert torch.equal(before[:, :, 1:], after[:, :, :-1])
    assert torch.equal(after, before.roll(1, dims=-1))
    assert ((edited != before).sum(dim=-1) == 1).all()
    assert torch.equal(after_edit, edited.roll(1, dims=-1))


@torch.no_grad()
def test_compiled_specialists_survive_serialization_and_match_batched_execution():
    lab = Lab()
    support, trace, _, _ = lab.sample(
        lab.train[:2], 4, 3, torch.Generator().manual_seed(2)
    )
    model = ProcessAutoencoder().eval()
    code = model.encoder(support, "causal")
    torch.testing.assert_close(code, model.encoder(support.flip(1), "causal"))
    for index, architecture in enumerate(ARCHITECTURES):
        weights = model.weights(code, index)
        reference = rollout(architecture.transition, weights, trace[:, :, 0])
        specialist = model.compile(code[0], index)
        assert not list(specialist.parameters())

        checkpoint = io.BytesIO()
        torch.save(specialist.state_dict(), checkpoint)
        checkpoint.seek(0)
        restored = Specialist(architecture, torch.zeros_like(weights[0]))
        restored.load_state_dict(torch.load(checkpoint, weights_only=True))
        torch.testing.assert_close(restored(trace[0, :, 0]), reference[0])
