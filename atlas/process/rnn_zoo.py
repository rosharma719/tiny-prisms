"""Range-fetch and replay a bounded slice of the released formal-language RNN zoo."""

import argparse
from hashlib import file_digest
import json
from math import prod
from pathlib import Path

import numpy as np

ARCHIVE = "formal_languages_tokens_4_length_42_2x32"
URL = f"https://zenodo.org/records/10835106/files/{ARCHIVE}.zip?download=1"
ARCHIVE_SIZE = 558251502


def read_prefix(archive, name, stop):
    with archive.open(f"{ARCHIVE}/{name}.npy") as reader:
        version = np.lib.format.read_magic(reader)
        if version != (1, 0):
            raise ValueError(f"unexpected NPY format {version} in {name}")
        shape, column_major, dtype = np.lib.format.read_array_header_1_0(reader)
        if column_major or dtype.hasobject or not 1 <= stop <= shape[0]:
            raise ValueError(f"unsupported array layout or row span in {name}")
        prefix = (stop, *shape[1:])
        count = prod(prefix)
        data = reader.read(count * dtype.itemsize)
        if len(data) != count * dtype.itemsize:
            raise ValueError(f"truncated range in {name}")
        return np.frombuffer(data, dtype=dtype).reshape(prefix)


def fetch(args):
    from remotezip import RemoteFetcher, RemoteZip

    class FixedSize(RemoteFetcher):
        # Zenodo serves range GETs even when a HEAD request fails.
        def get_file_size(self):
            return ARCHIVE_SIZE

    with RemoteZip(URL, fetcher=FixedSize, support_suffix_range=False, timeout=30) as archive:
        config = json.loads(archive.read(f"{ARCHIVE}/args.json"))
        prefix = read_prefix(archive, "num_step_correct", args.teachers * 9)
        chosen = []
        for teacher in np.unique(prefix[:, 0])[:args.teachers]:
            members = np.flatnonzero(prefix[:, 0] == teacher)
            if len(members) != 9:
                raise ValueError(f"incomplete checkpoint series for run {teacher}")
            chosen.append(int(members[np.argmax(prefix[members, 1])]))
        if len(chosen) != args.teachers:
            raise ValueError("archive prefix did not contain the requested distinct teachers")
        stop = max(chosen) + 1
        arrays = {name: read_prefix(archive, name, stop)[chosen]
                  for name in ("parameters", "sequences", "logits", "tasks")}
        arrays["provenance"] = prefix[chosen]
    args.data.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.data, **arrays)
    args.data.with_suffix(".json").write_text(json.dumps({
        "archive": URL, "archive_bytes": ARCHIVE_SIZE, "checkpoint_rows": chosen,
        "model_config": config,
    }, indent=2) + "\n")
    print(f"Fetched {len(chosen)} independently trained language RNNs to {args.data}")


def network(config, alphabet):
    import torch

    class Teacher(torch.nn.Module):
        def __init__(self):
            super().__init__()
            hidden = config["policy_hidden_size"]
            self.lstm = torch.nn.LSTM(alphabet if config["one_hot_input"] else 1,
                                      hidden, config["policy_num_layers"], batch_first=True)
            self.linear = torch.nn.Linear(hidden, alphabet)

        def forward(self, inputs, state=None):
            values, final = self.lstm(inputs, state)
            return self.linear(values).log_softmax(-1), final

    return Teacher().eval()


def permuted_state(state, permutations):
    """Couple each LSTM unit's four gates, recurrence, successor layer and final readout."""
    import torch

    hidden = len(permutations[0])
    updated = {name: value.clone() for name, value in state.items()}
    for layer, perm in enumerate(permutations):
        rows = (torch.arange(4)[:, None] * hidden + perm).flatten()
        input_name, recurrent_name = f"lstm.weight_ih_l{layer}", f"lstm.weight_hh_l{layer}"
        updated[input_name] = state[input_name][rows]
        if layer:
            updated[input_name] = updated[input_name][:, permutations[layer - 1]]
        updated[recurrent_name] = state[recurrent_name][rows][:, perm]
        for side in ("ih", "hh"):
            name = f"lstm.bias_{side}_l{layer}"
            updated[name] = state[name][rows]
    updated["linear.weight"] = state["linear.weight"][:, permutations[-1]]
    return updated


def audit(args):
    from time import perf_counter

    import torch
    from torch.nn import functional as F

    torch.set_num_threads(1)
    info = json.loads(args.data.with_suffix(".json").read_text())
    config = info["model_config"]
    rng = torch.Generator().manual_seed(61098)
    report = []
    start = perf_counter()
    with np.load(args.data) as values, torch.no_grad():
        alphabet = values["logits"].shape[-1]
        teacher = network(config, alphabet)
        alternative = network(config, alphabet)
        for ids, vector, stored, prob in zip(values["provenance"], values["parameters"],
                                              values["sequences"], values["logits"], strict=True):
            torch.nn.utils.vector_to_parameters(torch.from_numpy(vector.copy()), teacher.parameters())
            sequences = torch.from_numpy(stored[:, :-1]).long()
            inputs = F.one_hot(sequences, alphabet).float() if config["one_hot_input"] else (
                sequences.unsqueeze(-1).float()
            )
            saved = torch.from_numpy(prob).float()
            predicted, _ = teacher(inputs)
            finite_error = (predicted - saved).abs()
            permutations = [torch.randperm(config["policy_hidden_size"], generator=rng)
                            for _ in range(config["policy_num_layers"])]
            alternative.load_state_dict(permuted_state(teacher.state_dict(), permutations))
            transformed, _ = alternative(inputs)
            # Give both coordinate systems the same intervention by swapping two example states.
            midpoint = inputs.shape[1] // 2
            _, middle = teacher(inputs[:, :midpoint])
            _, permuted_middle = alternative(inputs[:, :midpoint])
            edited, _ = teacher(inputs[:, midpoint:], tuple(x.roll(1, dims=1) for x in middle))
            edited_view, _ = alternative(inputs[:, midpoint:],
                                          tuple(x.roll(1, dims=1) for x in permuted_middle))
            unchanged, _ = teacher(inputs[:, midpoint:], middle)
            agree = (predicted.argmax(-1) == saved.argmax(-1))
            report.append({
                "teacher": int(ids[0]), "step": int(ids[1]), "released_correct": int(ids[2]),
                "stored_argmax_match": int(agree.sum()), "stored_positions": agree.numel(),
                "stored_mean_abs_logprob": float(finite_error.mean()),
                "natural_view_max_error": float((transformed - predicted).abs().max()),
                "edited_view_max_error": float((edited_view - edited).abs().max()),
                "active_edit_positions": int((edited.argmax(-1) != unchanged.argmax(-1)).sum()),
            })
    with args.data.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    result = {**info, "sha256": digest, "teachers": report, "cpu_wall_seconds": perf_counter() - start}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Replayed {len(report)} released networks and audited natural and edited parameter views")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fetch", "audit"))
    parser.add_argument("--teachers", type=int, default=24)
    parser.add_argument("--data", type=Path, default=Path("runs/process/rnn-zoo/formal-prefix.npz"))
    parser.add_argument("--out", type=Path, default=Path("runs/process/rnn-zoo-audit.json"))
    args = parser.parse_args()
    if not 1 <= args.teachers <= 64:
        parser.error("use a bounded prefix of 1–64 independent teachers")
    (fetch if args.stage == "fetch" else audit)(args)


if __name__ == "__main__":
    main()
