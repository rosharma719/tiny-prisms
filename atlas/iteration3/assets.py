"""Acquire and verify pinned public assets without using credentials."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path("runs/iteration3").resolve()
LOCK = Path("configs/iteration3_assets.json")
MANIFEST = json.loads(LOCK.read_text())


def verify(path, record):
    size = path.stat().st_size
    with path.open("rb") as handle:
        if size != record["bytes"]:
            raise ValueError(f"Unexpected size for {path}: {size}")
        if "sha256" in record:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
            expected = record["sha256"]
        else:
            git_blob = hashlib.sha1(f"blob {size}\0".encode())
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                git_blob.update(block)
            digest = git_blob.hexdigest()
            expected = record["git_blob_sha1"]
    if digest != expected:
        raise ValueError(f"Checksum mismatch for {path}")
    return digest


def acquire(repo, record, download=True):
    path = ROOT / "assets" / record["local"]
    try:
        digest = verify(path, record)
    except (FileNotFoundError, ValueError):
        if not download:
            raise
        path.parent.mkdir(parents=True, exist_ok=True)
        url = record.get("download", f"{repo['url']}/resolve/{repo['revision']}/{record['name']}")
        tmp = path.with_suffix(path.suffix + ".part")
        subprocess.run(["curl", "-fLsS", "--retry", "2", "-o", str(tmp), url], check=True)
        digest = verify(tmp, record)
        tmp.replace(path)
    print(digest, record["local"], flush=True)


def checkout(repo):
    path = ROOT / "upstream" / repo["directory"]
    if not path.exists():
        path.mkdir(parents=True)
        subprocess.run(["git", "init", "-q", str(path)], check=True)
    current = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"],
                             capture_output=True, text=True)
    if current.stdout.strip() != repo["revision"]:
        subprocess.run(["git", "-C", str(path), "fetch", "-q", "--depth=1",
                        repo["url"] + ".git", repo["revision"]], check=True)
        subprocess.run(["git", "-C", str(path), "checkout", "-q", "--detach", "FETCH_HEAD"],
                       check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    with ThreadPoolExecutor(max_workers=6) as executor:
        jobs = [executor.submit(acquire, repo, f, not args.verify_only)
                for repo in MANIFEST["assets"].values() for f in repo["files"] if "local" in f]
        if not args.verify_only:
            jobs += [executor.submit(checkout, repo) for repo in MANIFEST["upstreams"].values()
                     if "directory" in repo]
        for job in jobs:
            job.result()


if __name__ == "__main__":
    main()
