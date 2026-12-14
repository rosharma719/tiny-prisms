"""Produce LAPE vectors for real Theta with a local Qwen3-Embedding-8B, validated against Theta's store.

Run with the Theta environment (it provides the `theta` package):

    runs/emergence/theta-env/bin/python -m atlas.thetabridge.lape validate
    runs/emergence/theta-env/bin/python -m atlas.thetabridge.lape embed --name stage9 --models stage9

`validate` embeds strings that already have vectors in Theta's bundled LAPE store and compares them
after Theta's own preprocessing (first 512 dimensions, normalized). `embed` refuses to run unless a
passing validation report exists for the same producer settings.
"""

import argparse
import json
import random
import subprocess
import time
import urllib.request
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file, save_file
from theta.lape import LAYER_PROMPT, LAPEStore, layer_string
from theta.prompt import prepare_lape

THETA = "weightspacelabs/theta-200M"
THETA_REVISION = "1ca50ef01360affdefa2f704371f9d51ba7291d8"
GGUF_REPO, GGUF_FILE = "Qwen/Qwen3-Embedding-8B-GGUF", "Qwen3-Embedding-8B-Q8_0.gguf"
OUTPUT = Path("configs/theta_lape")
PORT = 8089
MEAN_MIN, WORST_MIN, SAMPLE = 0.999, 0.995, 200
DIM = 512


class Producer:
    """A llama.cpp server running the official Qwen3-Embedding-8B GGUF with last-token pooling."""

    def __init__(self, threads=4):
        model = hf_hub_download(GGUF_REPO, GGUF_FILE)
        self.settings = {"repo": GGUF_REPO, "file": GGUF_FILE, "pooling": "last"}
        self.process = subprocess.Popen(
            ["llama-server", "-m", model, "--embedding", "--pooling", "last", "-c", "1024", "-b", "1024",
             "-ub", "1024", "-t", str(threads), "--port", str(PORT), "--log-disable"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(600):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2)
                return
            except Exception:
                time.sleep(1)
        raise RuntimeError("llama-server did not become ready")

    def __call__(self, texts):
        vectors = []
        for text in texts:
            request = urllib.request.Request(
                f"http://127.0.0.1:{PORT}/v1/embeddings", data=json.dumps({"input": text}).encode(),
                headers={"Content-Type": "application/json"})
            vectors.append(json.load(urllib.request.urlopen(request, timeout=600))["data"][0]["embedding"])
        return torch.tensor(vectors, dtype=torch.float32)

    def close(self):
        self.process.terminate()
        self.process.wait()


def store():
    folder = Path(hf_hub_download(THETA, "preprocessing/lape_config.json", revision=THETA_REVISION)).parent
    config = json.loads((folder / "lape_config.json").read_text())
    assert config["layer_prompt"] == LAYER_PROMPT, "package prompt differs from the checkpoint's"
    return LAPEStore(folder)


def similarity(raw, reference):
    return torch.nn.functional.cosine_similarity(prepare_lape(raw, DIM).float(), reference.float(), dim=0).item()


def validate(args):
    lape = store()
    keys = list(lape.index)
    sample = random.Random(args.seed).sample(keys, SAMPLE)
    producer = Producer(args.threads)
    try:
        raw = producer([LAYER_PROMPT + text for text in sample])
    finally:
        producer.close()
    reference = lape.lookup(sample)
    scores = [similarity(vector, reference[text]) for vector, text in zip(raw, sample)]
    report = {**producer.settings, "theta": THETA, "theta_revision": THETA_REVISION, "sample": SAMPLE,
              "seed": args.seed, "mean_cosine": sum(scores) / len(scores), "min_cosine": min(scores),
              "thresholds": {"mean": MEAN_MIN, "min": WORST_MIN}}
    report["passed"] = report["mean_cosine"] >= MEAN_MIN and report["min_cosine"] >= WORST_MIN
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


def model_strings(names):
    strings = set()
    if "process-mlp" in names:
        from atlas.process.teacher_weights import ArrayMLP

        strings |= {layer_string(key, tuple(value.shape))
                    for key, value in ArrayMLP().state_dict().items()}
    if "stage9" in names:
        from atlas.stage9.model import Reasoner, WitnessReasoner
        for width in (8, 16, 48):
            for model in (Reasoner(width), WitnessReasoner(width)):
                strings |= {layer_string(k, tuple(v.shape)) for k, v in model.state_dict().items()
                            if v.is_floating_point() and v.numel()}
    return sorted(strings)


def embed(args):
    report = json.loads((OUTPUT / "validation.json").read_text())
    if not report["passed"]:
        raise SystemExit("LAPE producer failed validation against Theta's store; refusing to embed")
    strings = model_strings(args.models)
    producer = Producer(args.threads)
    try:
        raw = producer([LAYER_PROMPT + text for text in strings])
    finally:
        producer.close()
    save_file({"embeddings": raw}, OUTPUT / f"{args.name}.safetensors")
    (OUTPUT / f"{args.name}.json").write_text(json.dumps(strings, indent=1) + "\n")
    print(f"wrote {len(strings)} LAPE vectors to {OUTPUT / args.name}.safetensors")


def load(name):
    """Map layer strings to raw producer vectors (Theta's pipeline does its own 512-d normalization)."""
    strings = json.loads((OUTPUT / f"{name}.json").read_text())
    return dict(zip(strings, load_file(OUTPUT / f"{name}.safetensors")["embeddings"]))


def lape_for(model, table):
    return {k: table[layer_string(k, tuple(v.shape))] for k, v in model.state_dict().items()
            if v.is_floating_point() and v.numel()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("validate", "embed"))
    parser.add_argument("--name", default="stage9")
    parser.add_argument("--models", nargs="+", default=["stage9"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    validate(args) if args.command == "validate" else embed(args)


if __name__ == "__main__":
    main()
