"""Generate familiar-rule controls from official RE-ARC generators."""

import json
import random
import signal
import sys

from .assets import ROOT
from .provenance import grid_area
from .transfer_data import OUT, donor_ids, valid, write_json


def generate():
    sys.path.insert(0, str(ROOT / "upstream/re-arc"))
    import generators
    import verifiers

    def timeout(_sig, _frame):
        raise TimeoutError("RE-ARC generator timed out")

    signal.signal(signal.SIGALRM, timeout)
    adapt = json.loads((OUT / "adaptation.json").read_text())
    families = donor_ids() - {x["family"] for x in adapt.values()}
    available = sorted(name.removeprefix("generate_") for name in dir(generators)
                       if name.startswith("generate_") and name.removeprefix("generate_") in families)
    cohort = {}
    for family in random.Random(41805).sample(available, len(available)):
        maker = getattr(generators, f"generate_{family}")
        verifier = getattr(verifiers, f"verify_{family}")
        sets = []
        try:
            signal.alarm(4)
            for high, bounds in enumerate(((0, .35), (.65, 1))):
                random.seed(f"41805:{family}:{high}")
                examples = {}
                for _ in range(50):
                    case = maker(*bounds)
                    if all(grid_area(case[k]) <= 180 for k in ("input", "output")):
                        if verifier(case["input"]) != case["output"]:
                            continue
                        examples.setdefault(case["input"], case)
                    if len(examples) == 9:
                        break
                if len(examples) != 9:
                    break
                sets.append(list(examples.values()))
        except (TimeoutError, ValueError, IndexError, TypeError, StopIteration, RuntimeError):
            pass
        finally:
            signal.alarm(0)
        if len(sets) != 2:
            continue
        easy, hard = sets
        for i in range(3):
            rules = [
                ("fresh", easy[:3], easy[6+i]),
                ("alternate_demo", easy[3:6], easy[6+i]),
                ("harder_generator", easy[:3], hard[6+i]),
            ]
            for cell, demos, query in rules:
                task = dict(family=family, train=demos, test=[query], cell=cell)
                if valid(task):
                    cohort[f"{family}-{cell}-{i}"] = task
        if len({x["family"] for x in cohort.values()}) >= 6:
            break
    return cohort


if __name__ == "__main__":
    rows = generate()
    print(write_json("familiar.json", rows), len(rows))
