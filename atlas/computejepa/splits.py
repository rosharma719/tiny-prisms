"""Program-family and composition splits that keep held-out programs unseen.

Programs are grouped with a union-find before anything is held out. Two
programs share a group when they compute the same function on every input, or
when they use the same unordered pair of primitives (so "a then b" and
"b then a" fall on the same side). A whole group goes to one side of a split.

* Composition split: held-out groups use only primitives that also appear in
  training, in both first and second position, but never in the held-out
  combination.
* Family split: every program that uses a given primitive (toy world) or
  belongs to a given family (InterpBench) is held out.
"""
from __future__ import annotations

import json
import random
from collections import defaultdict


class UnionFind:
    def __init__(self, items):
        self.p = {i: i for i in items}

    def find(self, i):
        while self.p[i] != i:
            self.p[i] = self.p[self.p[i]]
            i = self.p[i]
        return i

    def union(self, a, b):
        self.p[self.find(a)] = self.find(b)


def group_programs(programs):
    """programs: dict name -> dict(prims=tuple, function=hashable, aliases=list[tuple])."""
    uf = UnionFind(list(programs))
    by_fn, by_pair = defaultdict(list), defaultdict(list)
    for name, p in programs.items():
        by_fn[p["function"]].append(name)
        for prims in [p["prims"], *p.get("aliases", [])]:
            by_pair[frozenset(prims)].append(name)
    for names in [*by_fn.values(), *by_pair.values()]:
        for n in names[1:]:
            uf.union(names[0], n)
    groups = defaultdict(list)
    for n in programs:
        groups[uf.find(n)].append(n)
    return sorted((sorted(g) for g in groups.values()), key=lambda g: g[0])


def _positions(programs, names):
    first, second = set(), set()
    for n in names:
        for prims in [programs[n]["prims"], *programs[n].get("aliases", [])]:
            first.add(prims[0]); second.add(prims[-1])
    return first, second


def composition_split(programs, n_test_groups, seed):
    groups = group_programs(programs)
    all_prims = {q for p in programs.values() for q in p["prims"]}
    rng = random.Random(seed)
    order = list(range(len(groups)))
    rng.shuffle(order)
    test = []
    for gi in order:
        if len(test) == n_test_groups:
            break
        trial = test + [gi]
        train_names = [n for j, g in enumerate(groups) if j not in trial for n in g]
        first, second = _positions(programs, train_names)
        if all_prims <= first and all_prims <= second:
            test = trial
    test_names = sorted(n for j in test for n in groups[j])
    train_names = sorted(n for j, g in enumerate(groups) if j not in test for n in g)
    return dict(kind="composition", seed=seed, train=train_names, test=test_names,
                n_groups=len(groups), n_test_groups=len(test))


def family_split(programs, family_of, held_family):
    """family_of: name -> set of family labels (a toy program has two, one per primitive)."""
    groups = group_programs(programs)
    test = sorted(n for g in groups if any(held_family in family_of[m] for m in g) for n in g)
    train = sorted(n for n in programs if n not in set(test))
    return dict(kind="family", held_out=held_family, train=train, test=test)


def check_split(programs, split):
    """Assert nothing held out is seen in training: no shared function, no shared
    unordered primitive pair."""
    tr_fn = {programs[n]["function"] for n in split["train"]}
    tr_pairs = {frozenset(pr) for n in split["train"] for pr in [programs[n]["prims"], *programs[n].get("aliases", [])]}
    for n in split["test"]:
        assert programs[n]["function"] not in tr_fn, n
        for pr in [programs[n]["prims"], *programs[n].get("aliases", [])]:
            assert frozenset(pr) not in tr_pairs, n
    return True


def toy_programs():
    from .toyworld import all_inputs, all_programs
    progs, aliases = all_programs()
    X = all_inputs()
    out = {}
    for p in progs:
        out[p.name] = dict(prims=p.prims, function=hash(p(X).numpy().tobytes()),
                           aliases=[tuple(a.split(">")) for a in aliases.get(p.name, [])])
    return out


def interpbench_family_splits():
    from .interpbench_cases import rows
    rs = [r for r in rows() if r["family"] != "non_tracr"]
    fams = sorted({r["family"] for r in rs})
    return [dict(kind="family", held_out=f,
                 train=sorted(r["case_id"] for r in rs if r["family"] != f),
                 test=sorted(r["case_id"] for r in rs if r["family"] == f)) for f in fams]


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/computejepa/splits.json")
    a = ap.parse_args()
    progs = toy_programs()
    from .toyworld import PRIMITIVES
    groups = group_programs(progs)
    comp = [composition_split(progs, 6, s) for s in range(3)]
    fam = [family_split(progs, {n: set(p["prims"]) for n, p in progs.items()}, f) for f in PRIMITIVES]
    for s in comp + fam:
        check_split(progs, s)
    res = dict(toy=dict(n_programs=len(progs), n_groups=len(groups), groups=groups,
                        composition=comp, family=fam),
               interpbench_family_description_level=interpbench_family_splits())
    with open(a.out, "w") as f:
        json.dump(res, f, indent=2)
    print(f"toy: {len(progs)} distinct programs in {len(groups)} groups")
    for s in comp:
        print(f"composition seed {s['seed']}: train {len(s['train'])}, test {len(s['test'])} ({s['n_test_groups']} groups) {s['test']}")
    for s in fam:
        print(f"family -{s['held_out']}: train {len(s['train'])}, test {len(s['test'])}")
    for s in res["interpbench_family_description_level"]:
        print(f"interpbench -{s['held_out']}: train {len(s['train'])}, test {len(s['test'])}")
