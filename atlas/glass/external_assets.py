"""Acquire selected pinned dependencies for the external Glass experiments."""

import argparse
import json
import subprocess
from pathlib import Path

from huggingface_hub import snapshot_download

OUT = Path("runs/glass/upstream")
LOCK = Path("configs/glass_external_assets.json")


def checkout(path, record):
    rev = record["revision"]
    if not path.exists():
        subprocess.run(["git", "init", "-q", str(path)], check=True)
    head = subprocess.run(
        ["git", "-C", path, "rev-parse", "--verify", "HEAD"],
        check=False,
        capture_output=True,
        text=True,
    )
    if head.stdout.strip() == rev:
        return
    subprocess.run(
        ["git", "-C", path, "fetch", "--depth=1", record["url"], rev], check=True
    )
    subprocess.run(
        ["git", "-C", path, "checkout", "--detach", "FETCH_HEAD"], check=True
    )


def main():
    records = json.loads(LOCK.read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "assets", nargs="+", choices=sorted(records["git"] | records["hub"])
    )
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for name in args.assets:
        path = OUT / name
        if name in records["git"]:
            checkout(path, records["git"][name])
        else:
            snapshot_download(local_dir=path, token=False, **records["hub"][name])
        print(path, flush=True)


if __name__ == "__main__":
    main()
