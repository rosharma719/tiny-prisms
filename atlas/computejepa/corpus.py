"""A larger procedurally generated corpus of programs and implementations.

Programs are sequences of 1 to 4 primitives from the 24 in toyworld.REGISTRY.
Every candidate is run on all 16,807 inputs and programs are deduplicated by
their exact outputs, so two sequences that compute the same function count once.

Held-out families: a few unordered primitive pairs are chosen as held out. A
function is a test function if ANY sequence that computes it uses both
primitives of a held-out pair. Training programs never use a held-out pair and
never compute a test function. Every primitive still appears in training.
Training sets are nested (35 within 100 within 300 within 1,000) and the test
set is fixed, so program count is the only thing that changes in the sweep.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import random
import time

import torch

from .toyworld import REGISTRY, Program, all_inputs, train_bank

torch.set_flush_denormal(True)


def fingerprint(y):
    return hashlib.sha1(y.cpu().numpy().astype("int8").tobytes()).hexdigest()


def enumerate_functions(depth4_samples=30000, seed=0, log=print):
    X = all_inputs()
    prims = list(REGISTRY)
    rng = random.Random(seed)
    seqs = [(p,) for p in prims]
    seqs += [s for s in itertools.product(prims, repeat=2) if s[0] != s[1]]
    seqs += [s for s in itertools.product(prims, repeat=3) if s[0] != s[1] and s[1] != s[2]]
    d4 = set()
    while len(d4) < depth4_samples:
        s = tuple(rng.choice(prims) for _ in range(4))
        if all(s[i] != s[i + 1] for i in range(3)):
            d4.add(s)
    seqs += sorted(d4)
    funcs = {}  # fingerprint -> dict(seqs=[...], const=bool)
    ident = fingerprint(X)
    t0 = time.time()
    cache = {}
    for s in seqs:
        # reuse prefix outputs
        y = cache.get(s[:-1]) if len(s) > 1 else X
        if y is None:
            y = Program(s[:-1])(X)
        y = REGISTRY[s[-1]](y)
        if len(s) <= 2:
            cache[s] = y
        fp = fingerprint(y)
        if fp == ident:
            continue
        f = funcs.setdefault(fp, dict(seqs=[], n_out=int(torch.unique(y).numel()), constant=bool((y == y[0]).all())))
        f["seqs"].append(s)
    log(f"{len(seqs)} sequences -> {len(funcs)} distinct functions ({time.time()-t0:.0f}s)")
    return {fp: f for fp, f in funcs.items() if not f["constant"]}


def make_split(funcs, n_heldout_pairs=6, n_test=30, train_sizes=(35, 100, 300, 1000), seed=0):
    # the same arguments give the same split on any machine
    rng = random.Random(seed)
    prims = sorted(REGISTRY)
    pairs = [frozenset(p) for p in itertools.combinations(prims, 2)]
    while True:
        held = rng.sample(pairs, n_heldout_pairs)

        def uses_held(s):
            return any(p <= set(s) for p in held)

        test_fp = [fp for fp, f in funcs.items() if any(uses_held(s) for s in f["seqs"])]
        train_fp = [fp for fp, f in funcs.items() if fp not in set(test_fp)]
        seen = {q for fp in train_fp for s in funcs[fp]["seqs"] for q in s}
        if seen == set(prims) and len(test_fp) >= n_test:
            break
    # shortest sequence as each function's name
    name = {fp: min(funcs[fp]["seqs"], key=lambda s: (len(s), s)) for fp in funcs}
    rng.shuffle(train_fp)
    # nested training sets: keep all single primitives that survived, then fill in random order
    singles = [fp for fp in train_fp if len(name[fp]) == 1]
    rest = [fp for fp in train_fp if len(name[fp]) > 1]
    order = singles + rest
    test_pick = rng.sample(sorted(test_fp), n_test)
    return dict(held_pairs=[sorted(p) for p in held],
                n_train_pool=len(train_fp), n_test_pool=len(test_fp),
                test=[list(name[fp]) for fp in test_pick],
                train_order=[list(name[fp]) for fp in order[: max(train_sizes)]],
                train_sizes=list(train_sizes))


def _train_chunk(job):
    programs, seed, steps, threads = job
    torch.set_num_threads(threads)
    torch.set_flush_denormal(True)
    progs = [Program(tuple(p)) for p in programs]
    bank, _, acc = train_bank(progs, [seed], steps=steps, log=lambda s: None)
    return bank.state_dict(), acc


def build_banks(programs, seeds, path, steps, chunk, log=print, workers=1, threads=2):
    """Train implementations in chunks of `chunk` programs. With workers > 1,
    chunks train in parallel processes (one per CPU core group). Nets that are
    not exact are kept but flagged by `acc`, and runs skip them."""
    out = dict(programs=[tuple(p) for p in programs], banks=[])
    for seed in seeds:
        jobs = [(programs[c0:c0 + chunk], seed * 1000 + c0, steps, threads) for c0 in range(0, len(programs), chunk)]
        t0 = time.time()
        if workers > 1:
            import multiprocessing as mp
            with mp.get_context("spawn").Pool(workers) as pool:
                results = pool.map(_train_chunk, jobs)
        else:
            results = []
            for j in jobs:
                results.append(_train_chunk(j))
                log(f"seed {seed} chunk {len(results)}/{len(jobs)} ({time.time()-t0:.0f}s)")
        states, accs = zip(*results)
        acc = torch.cat(accs)
        log(f"seed {seed}: exact>=0.99 {int((acc>=0.99).sum())}/{len(programs)} ({time.time()-t0:.0f}s)")
        st = {k: torch.cat([s_[k] for s_ in states]) for k in states[0]}
        out["banks"].append(dict(state=st, acc=acc))
        torch.save(out, path)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-out", default="runs/computejepa/corpus_split.json")
    ap.add_argument("--bank-out", default="runs/computejepa/corpus_bank.pt")
    ap.add_argument("--n-train", type=int, default=300)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--chunk", type=int, default=110)
    ap.add_argument("--split-only", action="store_true")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--reuse-split", action="store_true")
    ap.add_argument("--workers", type=int, default=1, help="parallel chunk trainers (CPU); keep 1 on a GPU")
    ap.add_argument("--seed2-all", action="store_true", help="train the third implementation for every program")
    a = ap.parse_args()
    if a.reuse_split:
        split = json.load(open(a.split_out))
    else:
        funcs = enumerate_functions()
        split = make_split(funcs, train_sizes=(35, 100, 300, max(1000, a.n_train)))
    from collections import Counter
    split["depth_counts_train_order"] = dict(Counter(len(s) for s in split["train_order"]))
    if not a.reuse_split:
        split["n_functions"] = len(funcs)
    json.dump(split, open(a.split_out, "w"), indent=1)
    print({k: v for k, v in split.items() if k not in ("train_order", "test")})
    if not a.split_only:
        torch.set_num_threads(a.threads)
        progs = split["test"] + split["train_order"][: a.n_train]
        # seeds 0 and 1 for every program; seed 2 (unseen implementations) for
        # the test programs and the first 35 training programs only
        kw = dict(workers=a.workers, threads=a.threads)
        out = build_banks(progs, [0, 1], a.bank_out, a.steps, a.chunk, **kw)
        third = progs if a.seed2_all else progs[: len(split["test"]) + 35]
        extra = build_banks(third, [2], a.bank_out + ".seed2", a.steps, a.chunk, **kw)
        out["banks"].append(extra["banks"][0])
        torch.save(out, a.bank_out)
