"""Generate and audit multiple renderings of Stage 3 induction episodes."""

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from atlas.stage3 import tasks

OUT = Path("runs/glass")
VIEWS = ("grid", "expression", "english", "english-reordered")
LABELS = "ABCDEFGHI"
KNOWN = tasks.grammar(tasks.MAX_DEPTH)
SPLITS = (
    "specialist",
    "recipient",
    "development",
    "fresh",
    "renderer",
    "composition",
    "depth",
    "constructible",
    "new-operation",
    "ambiguous",
)
GRAMMAR_SPLIT = {
    "new-operation": "novel",
    **{name: name for name in ("composition", "depth", "constructible")},
}
ENGLISH = re.compile(
    r"([A-I]) links to ([A-I]); tags (\d+)/(\d+); ranks (\d+)/(\d+) choose ([A-I])/([A-I]); requires (\d+)/(\d+); holds (\d+)/(\d+)\."
)
REORDERED = re.compile(
    r"At ([A-I]), the assignment is (\d+)/(\d+), the requirement is (\d+)/(\d+), the link is ([A-I]), the tags are (\d+)/(\d+), and ranks (\d+)/(\d+) select ([A-I])/([A-I])\."
)


def digest(data):
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def unpack(cards):
    """Convert the generator's feature rows to a lossless symbolic scene for its rules."""
    fields = {name: cards[:, span] for name, span in tasks.FIELDS.items()}
    index = {
        name: a.argmax(1)
        for name, a in fields.items()
        if name not in ("scores", "choices", "left_tag", "right_tag")
    }
    scores = fields["scores"]
    ranks = np.unique(scores, return_inverse=True)[1].reshape(scores.shape)
    bits = 2 ** np.arange(5)
    choices = fields["choices"].reshape(-1, 2, tasks.ENTITIES).argmax(-1)
    rows = np.column_stack(
        (
            index["binding"],
            fields["left_tag"] @ bits,
            fields["right_tag"] @ bits,
            ranks,
            choices,
            fields["requirements"][:, :3].argmax(1),
            fields["requirements"][:, 3:].argmax(1),
            fields["assignment"][:, :3].argmax(1),
            fields["assignment"][:, 3:].argmax(1),
        )
    )
    return (
        int(index["symmetry"][0]),
        int(index["shift"][0]) + 1,
        rows.astype(int).tolist(),
    )


def transitions(scene):
    symmetry, shift, rows = scene
    binding, left, right, a, b, first, second, x, total, col_x, col_y = np.asarray(
        rows
    ).T
    matching = {int(tag): i for i, tag in enumerate(right)}
    constraint = {
        (int(i), int(j)): k for k, (i, j) in enumerate(zip(col_x, col_y, strict=True))
    }
    return np.stack(
        (
            binding,
            [matching[int(tag)] for tag in left],
            np.where(a > b, first, second),
            [
                constraint[int(i), int((j - i) % 3)]
                for i, j in zip(x, total, strict=True)
            ],
            tasks.SPATIAL_MAPS[symmetry],
            [(i // 3) * 3 + (i + shift) % 3 for i in range(9)],
        )
    )


def render(scene, start, aliases, view):
    symmetry, shift, records = scene
    rows = [
        [aliases[r[0]], *r[1:5], aliases[r[5]], aliases[r[6]], *r[7:]] for r in records
    ]
    if view == "expression":
        return json.dumps(
            [symmetry, shift, aliases, aliases[start], rows], separators=(",", ":")
        )
    if view == "grid":
        tiles = [
            f"{label}=" + ",".join(map(str, row))
            for label, row in zip(aliases, rows, strict=True)
        ]
        return f"{symmetry} {shift} {aliases[start]}\n" + "\n".join(
            " ".join(tiles[i : i + 3]) for i in (0, 3, 6)
        )
    header = (
        f"The grid uses mode {symmetry} and offset {shift}. Start at {aliases[start]}."
    )
    lines = [header]
    for label, (link, t, u, a, b, c, d, x, y, g, h) in zip(aliases, rows, strict=True):
        if view == "english":
            lines.append(
                f"{label} links to {link}; tags {t}/{u}; ranks {a}/{b} choose {c}/{d}; requires {x}/{y}; holds {g}/{h}."
            )
        else:
            lines.append(
                f"At {label}, the assignment is {g}/{h}, the requirement is {x}/{y}, the link is {link}, the tags are {t}/{u}, and ranks {a}/{b} select {c}/{d}."
            )
    return "\n".join(lines)


def parse(text, view):
    if view == "expression":
        mode, shift, aliases, start, rows = json.loads(text)
    elif view == "grid":
        header, *grid = text.splitlines()
        mode, shift, start = header.split()
        tiles = [tile.split("=") for line in grid for tile in line.split()]
        aliases = "".join(x[0] for x in tiles)
        rows = [x[1].split(",") for x in tiles]
    else:
        header, *lines = text.splitlines()
        match = re.fullmatch(
            r"The grid uses mode (\d+) and offset (\d+). Start at ([A-I]).", header
        )
        mode, shift, start = match.groups()
        pattern = ENGLISH if view == "english" else REORDERED
        values = [pattern.fullmatch(line).groups() for line in lines]
        aliases = "".join(x[0] for x in values)
        order = (
            range(1, 12) if view == "english" else (5, 6, 7, 8, 9, 10, 11, 3, 4, 1, 2)
        )
        rows = [[x[i] for i in order] for x in values]
    if sorted(aliases) != list(LABELS) or len(rows) != 9:
        raise ValueError("Invalid entity layout")
    numeric = [
        [
            aliases.index(value) if i in (0, 5, 6) else int(value)
            for i, value in enumerate(row)
        ]
        for row in rows
    ]
    return (int(mode), int(shift), numeric), aliases.index(start), aliases


def authored(cards, starts, exact, rule, rng):
    scenes = [unpack(c) for c in cards]
    aliases = "".join(rng.permutation(list(LABELS)))
    assert all(
        np.array_equal(transitions(s), t) for s, t in zip(scenes, exact, strict=True)
    )
    outcomes = tasks.solutions(
        np.asarray(exact)[None], np.asarray(starts)[None], (rule,)
    )[0, :, 0]
    return scenes, [int(i) for i in starts], list(map(int, outcomes)), aliases


def serialize(parts, rule, split, key, count=None):
    scenes, starts, outputs, aliases = parts
    n = count if count is not None else len(scenes) - 1
    selected = [*range(n), len(scenes) - 1]
    allowed_views = (
        ("english", "english-reordered")
        if split == "renderer"
        else (
            ("grid", "expression")
            if split == "specialist"
            else ("english",)
            if split == "recipient"
            else VIEWS[:3]
        )
    )
    views = {}
    for view in allowed_views:
        rendered = [render(scenes[i], starts[i], aliases, view) for i in selected]
        for index, content in zip(selected, rendered, strict=True):
            decoded, start, code = parse(content, view)
            assert (
                decoded == scenes[index] and start == starts[index] and code == aliases
            )
        views[view] = {
            "demonstrations": [
                {"input": x, "output": aliases[outputs[i]]}
                for i, x in enumerate(rendered[:-1])
            ],
            "query": rendered[-1],
        }
    matrices = np.stack([transitions(scenes[i]) for i in selected])
    solutions = tasks.solutions(
        matrices[None], np.asarray([starts[i] for i in selected])[None], KNOWN
    )[0]
    agree = np.all(solutions[:-1] == np.asarray(outputs[:n])[:, None], axis=0)
    possible = sorted(set(map(int, solutions[-1, agree])))
    label = (
        "outside"
        if not np.any(agree)
        else "unique-rule"
        if agree.sum() == 1
        else "unique-answer"
        if len(possible) == 1
        else "ambiguous"
    )
    if rule != (tasks.NOVEL,) and int(outputs[-1]) not in possible:
        raise ValueError("Known generating rule did not survive its demonstrations")
    return {
        "id": key,
        "split": split,
        "family": tasks.OPERATIONS[rule[0]]
        if rule[0] < tasks.NOVEL
        else "column-shift",
        "program": rule,
        "scene_hashes": [digest(scenes[i]) for i in selected],
        "answer": aliases[outputs[-1]],
        "views": views,
        "verifier": {
            "status": label,
            "compatible_rules": int(agree.sum()),
            "possible_answers": [aliases[i] for i in possible],
        },
    }


def builtin(rng, split, count):
    semantic_split = GRAMMAR_SPLIT.get(split, "induction")
    rows = []
    for _ in range(30):
        batch = tasks.episodes(rng, count - len(rows), semantic_split)
        for i, rule in enumerate(batch.rules):
            parts = authored(
                batch.cards[i].numpy(),
                batch.starts[i].numpy(),
                batch.exact[i].numpy(),
                rule,
                rng,
            )
            row = serialize(
                parts,
                rule,
                split,
                f"{split}-{len(rows):06d}",
                1 if split == "ambiguous" else None,
            )
            if split == "ambiguous" and row["verifier"]["status"] != "ambiguous":
                continue
            if split == "new-operation" and row["verifier"]["status"] != "outside":
                raise ValueError("New operation has a known explanation")
            rows.append(row)
        if len(rows) == count:
            return rows
    raise RuntimeError(f"Unable to complete {split}")


def fixed(rng, rule, query_answer=None):
    for _ in range(256):
        cards, exact = tasks.scenes(rng, 5)
        starts = rng.integers(9, size=5)
        if query_answer is not None:
            answer = starts[-1]
            for operation in rule:
                answer = exact[-1, operation, answer]
            if answer != query_answer:
                continue
        return authored(cards, starts, exact, rule, rng), exact
    raise RuntimeError(
        f"Could not sample a scene for rule {rule}, answer {query_answer}"
    )


def factorial(rng, count):
    pairs = []
    for i in range(count):
        r0, r1 = (i % tasks.NOVEL,), ((i + 1) % tasks.NOVEL,)
        while True:
            base, exact = fixed(rng, r0)
            changed = tasks.solutions(exact[None], np.asarray(base[1])[None], (r1,))[
                0, :, 0
            ].tolist()
            a, b = base[2][-1], changed[-1]
            if a != b:
                break
        original = serialize(base, r0, "factorial", f"factorial-{i}-recipient")
        alternate = serialize(
            (base[0], base[1], changed, base[3]),
            r1,
            "factorial",
            f"factorial-{i}-alternate",
        )
        third = int(rng.choice([q for q in range(9) if q not in (a, b)]))
        arms = {}
        for other_rule in (False, True):
            for other_answer in (False, True):
                rule = r1 if other_rule else r0
                answer = third if other_answer else a
                donor, _ = fixed(rng, rule, query_answer=answer)
                # Match entity names across these arms so answer-copy is directly observable.
                donor = (*donor[:3], base[3])
                name = f"{int(other_rule)}{int(other_answer)}"
                rendered = serialize(
                    donor, rule, "factorial", f"factorial-{i}-donor-{name}"
                )
                assert (rendered["answer"] == original["answer"]) == (not other_answer)
                arms[name] = rendered
        pairs.append(
            {
                "recipient": original,
                "counterfactual": alternate,
                "donors": arms,
                "answers": {
                    "original": base[3][a],
                    "counterfactual": base[3][b],
                    "distinct_donor": base[3][third],
                },
            }
        )
    return pairs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--seed", type=int, default=108727)
    p.add_argument("--train", type=int, default=256)
    p.add_argument("--test", type=int, default=48)
    args = p.parse_args()
    if min(args.train, args.test) < 1:
        p.error("Split sizes must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    from collections import Counter

    manifest = {
        "version": 1,
        "seed": args.seed,
        "splits": {},
        "known_programs": len(KNOWN),
    }
    seen = set()
    for i, split in enumerate(SPLITS):
        rng = np.random.default_rng(np.random.SeedSequence([args.seed, i]))
        rows = builtin(
            rng,
            split,
            args.train if split in ("specialist", "recipient") else args.test,
        )
        scenes = {scene for row in rows for scene in row["scene_hashes"]}
        assert not scenes.intersection(seen)
        assert sum(len(row["scene_hashes"]) for row in rows) == len(scenes)
        seen.update(scenes)
        path = args.out / f"{split}.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        manifest["splits"][split] = {
            "n": len(rows),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "statuses": dict(Counter(row["verifier"]["status"] for row in rows)),
        }
    pairs = factorial(
        np.random.default_rng(np.random.SeedSequence([args.seed, len(SPLITS)])),
        args.test,
    )
    for pair in pairs:
        rows = [pair["recipient"], *pair["donors"].values()]
        scenes = {key for row in rows for key in row["scene_hashes"]}
        assert not scenes.intersection(seen)
        assert sum(len(row["scene_hashes"]) for row in rows) == len(scenes)
        seen.update(scenes)
    path = args.out / "factorial.json"
    path.write_text(json.dumps(pairs, indent=2) + "\n")
    manifest["factorial"] = {
        "n": len(pairs),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
