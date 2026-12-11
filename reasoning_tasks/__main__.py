"""Write a grid benchmark split as JSON Lines to standard output."""

import argparse
import json

from .generator import SPLITS, generate_tasks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=SPLITS, default="train")
    parser.add_argument("--mode", choices=("execution", "induction"), default="induction")
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--demonstrations", type=int, default=3)
    args = parser.parse_args()
    if args.count < 1 or args.demonstrations < 1:
        parser.error("--count and --demonstrations must be positive")
    for task in generate_tasks(args.split, args.count, args.seed, args.demonstrations):
        print(json.dumps(task.record(args.mode), separators=(",", ":")))


if __name__ == "__main__":
    main()
