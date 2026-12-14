import io

import pytest
import torch

from atlas.process.acquisition import Acquisition, standalone_observations
from atlas.process.artifact import load_specialist, parse_states, save_specialist
from atlas.process.corpus import array_view, observation, selection_trace
from atlas.process.models import ARCHITECTURES, ProcessAutoencoder, Specialist, rollout
from atlas.process.neural_teacher import observe
from atlas.process.rearc import verifier_trace
from atlas.process.representations import RepresentationCompiler
from atlas.process.sequential import FAMILIES, candidate_orders, new_primitives, uniquely_identified
from atlas.process.tasks import CELLS, PLACE, STATES, VALUES, Lab
from atlas.process.teacher_weights import ArrayMLP, MLP, pack_mlp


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


def test_standalone_acquisition_evidence_respects_the_input_split():
    lab = Lab()
    initial, after, edited, after_edit = standalone_observations(
        lab, len(lab.train_inputs), torch.Generator().manual_seed(4)
    ).unbind(dim=2)
    for states in (initial, edited):
        ids = (states * PLACE).sum(-1)
        assert torch.isin(ids, lab.train_inputs).all()
        assert not torch.isin(ids, lab.test_inputs).any()
    assert ((edited != initial).sum(-1) == 1).all()
    indices = torch.arange(len(lab.ops))
    torch.testing.assert_close(after, lab.step(indices, initial))
    torch.testing.assert_close(after_edit, lab.step(indices, edited))


@torch.no_grad()
def test_latent_updates_compile_without_changing_familiar_primitive_weights():
    lab = Lab()
    novel = torch.tensor([i for i, op in enumerate(lab.ops) if op.family == "compare"])
    evidence = standalone_observations(lab, 4, torch.Generator().manual_seed(4))
    model = Acquisition(ProcessAutoencoder(), "latent", len(novel)).eval()
    original = model.bank(evidence, novel)
    model.offset.fill_(1)
    updated = model.bank(evidence, novel)
    familiar = ~torch.isin(torch.arange(len(lab.ops)), novel)
    torch.testing.assert_close(original[familiar], updated[familiar])
    assert (original[novel] != updated[novel]).any(dim=-1).all()


def test_theta_teacher_layout_preserves_the_existing_mlp_execution():
    weights = torch.randn(3, MLP.count, generator=torch.Generator().manual_seed(12))
    states = torch.tensor([[0, 1, 2, 3], [3, 0, 4, 2]])
    teacher = ArrayMLP()
    teacher.set_packed(weights)
    torch.testing.assert_close(pack_mlp(teacher.state_dict()), weights)
    expected = Specialist(MLP, weights)(states, start=1)
    torch.testing.assert_close(teacher(states, start=1), expected)


def test_portable_specialist_preserves_its_architecture_and_trace(tmp_path):
    states = parse_states("[[0,1,2,3],[3,0,4,2]]")
    rng = torch.Generator().manual_seed(9)
    for architecture in ARCHITECTURES:
        specialist = Specialist(architecture, torch.randn(3, architecture.count, generator=rng))
        path = tmp_path / f"{architecture.name}.safetensors"
        save_specialist(specialist, path)
        loaded = load_specialist(path)
        assert loaded.architecture == architecture
        torch.testing.assert_close(loaded(states, start=1), specialist(states, start=1))

    with pytest.raises(ValueError, match="integers"):
        parse_states("[[true,1,2,3]]")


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


def test_sequential_families_do_not_change_the_pretraining_programs():
    lab = Lab(new_primitives())
    torch.testing.assert_close(lab.train, Lab().train)
    assert all(lab.ops[int(op)].family not in FAMILIES for op in lab.train.unique())


def test_order_candidates_hide_the_teacher_order_and_count_equivalent_programs():
    lab = Lab()
    rotate = [i for i, op in enumerate(lab.ops) if op.family == "permute"][:2]
    programs = torch.tensor([rotate, rotate[::-1]])
    choices = candidate_orders(programs)
    torch.testing.assert_close(choices[0], choices[1])
    starts = STATES[lab.test_inputs[:3]][None].expand(2, -1, -1)
    expected = lab.suffix(programs, starts, start=0)
    assert not uniquely_identified(lab, choices, starts, expected).any()


@torch.no_grad()
def test_representation_controls_cannot_read_the_withheld_modality():
    lab = Lab()
    support, trace, _, _ = lab.sample(lab.train[:2], 4, 2, torch.Generator().manual_seed(7))
    weights = torch.randn(2, 3, MLP.count, generator=torch.Generator().manual_seed(8))
    model = RepresentationCompiler(weights.unsqueeze(1)).eval()
    process_code = model.codes(weights, support, "process")
    torch.testing.assert_close(process_code, model.codes(weights.roll(1, dims=0), support, "process"))
    weight_code = model.codes(weights, support, "weight")
    torch.testing.assert_close(weight_code, model.codes(weights, support.roll(1, dims=0), "weight"))
    hybrid = model.codes(weights, support, "hybrid")
    changed = hybrid.clone()
    changed[:, 2] += 1
    before, _ = model.latent_rollout(trace[:, :, 0], hybrid)
    after, _ = model.latent_rollout(trace[:, :, 0], changed)
    torch.testing.assert_close(before[:, :, :2], after[:, :, :2])


def test_rearc_trace_captures_native_grid_and_branch_values():
    def verifier(grid):
        x0 = grid[::-1]
        x1 = x0 == grid
        return x0 if x1 else grid

    initial = ((1, 2), (3, 4))
    output, trace = verifier_trace(verifier, initial, lambda value: isinstance(value, tuple))
    assert output == initial
    assert trace == [
        {"name": "x0", "kind": "grid", "value": ((3, 4), (1, 2))},
        {"name": "x1", "kind": "bool", "value": False},
    ]
