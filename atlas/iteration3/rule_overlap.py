"""Screen donor exposure by executable rule agreement on ARC-Mini examples."""

from collections import Counter
import json
import signal
import sys
from time import perf_counter

from .assets import ROOT
from .family_audit import symmetries
from .transfer_data import OUT, donor_ids, pairs, write_json


def timed_out(_signum, _frame):
    raise TimeoutError("Verifier timed out on a foreign grid")


def oriented_pairs(episodes):
    observed = set()
    for task in episodes:
        for row in pairs(task):
            shape = tuple(map(tuple, row["input"]))
            label = tuple(map(tuple, row["output"]))
            observed.add((shape, label))
    cases = sorted(observed, key=lambda row: (-sum(c != 0 for r in row[0] for c in r), row))
    return list(zip(*(list(zip(symmetries(grid), symmetries(answer), strict=True))
                      for grid, answer in cases), strict=True))


def screen(verify, examples):
    try:
        try:
            signal.setitimer(signal.ITIMER_REAL, .06)
            for index, (grid, label) in enumerate(examples):
                if verify(grid) != label:
                    return index, "disagree"
            return len(examples), "agree"
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
    except TimeoutError:
        return 0, "timeout"
    except (ValueError, TypeError, IndexError, ZeroDivisionError, StopIteration, RuntimeError, KeyError, OverflowError):
        return 0, "unsupported"


def main():
    started = perf_counter()
    signal.signal(signal.SIGALRM, timed_out)
    sys.path.insert(0, str(ROOT / "upstream/re-arc"))
    import verifiers

    tasks = json.loads((OUT / "arc-mini-screened.json").read_text())
    source = donor_ids()
    registry = {name.removeprefix("verify_"): getattr(verifiers, name)
                for name in dir(verifiers) if name.startswith("verify_") and name.removeprefix("verify_") in source}
    results = {}
    for family in sorted({task["family"] for task in tasks.values()}):
        episodes = [task for task in tasks.values() if task["family"] == family]
        views = oriented_pairs(episodes)
        counts = Counter()
        matches = []
        for source_id, verify in registry.items():
            for index, examples in enumerate(views):
                passed, status = screen(verify, examples)
                counts[status] += 1
                if status == "agree":
                    matches.append(dict(parent_id=source_id, orientation=index, pairs=passed))
        results[family] = dict(matches=matches, comparisons=dict(counts), distinct_pairs=len(views[0]))
        print(family, len(matches), dict(counts), flush=True)
        write_json("semantic-overlap.json", dict(families=results, reference_verifiers=len(registry),
                                                total_families=len({task["family"] for task in tasks.values()}),
                                                seconds=perf_counter()-started))


if __name__ == "__main__":
    main()
