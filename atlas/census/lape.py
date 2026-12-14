"""LAPE vectors for the zoo's layer strings, from the producer validated for Theta.

Uses the same llama.cpp server, GGUF and pooling as `atlas.thetabridge.lape`, whose validation
report is in configs/theta_lape/validation.json. Before embedding, it re-checks 40 strings from
Theta's own store against the same thresholds, so a changed llama.cpp build cannot pass silently.

    runs/emergence/theta-env/bin/python -m atlas.census.lape
"""

import json
import random
import subprocess
import time
import urllib.request
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import save_file
from theta.lape import LAYER_PROMPT, LAPEStore, layer_string
from theta.prompt import prepare_lape

from .zoo import load

THETA = "weightspacelabs/theta-200M"
THETA_REVISION = "1ca50ef01360affdefa2f704371f9d51ba7291d8"
GGUF_REPO, GGUF_FILE = "Qwen/Qwen3-Embedding-8B-GGUF", "Qwen3-Embedding-8B-Q8_0.gguf"
OUTPUT = Path("configs/theta_lape")
PORT = 8091
MEAN_MIN, WORST_MIN, SAMPLE, DIM = 0.999, 0.995, 40, 512


def serve(threads=4):
    model = hf_hub_download(GGUF_REPO, GGUF_FILE, local_files_only=True)
    process = subprocess.Popen(
        ["llama-server", "-m", model, "--embedding", "--pooling", "last", "-c", "1024", "-b", "1024",
         "-ub", "1024", "-t", str(threads), "--port", str(PORT), "--log-disable"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(600):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2)
            return process
        except Exception:
            time.sleep(1)
    process.terminate()
    raise RuntimeError("llama-server did not become ready")


def embed(texts):
    out = []
    for text in texts:
        request = urllib.request.Request(
            f"http://127.0.0.1:{PORT}/v1/embeddings", data=json.dumps({"input": text}).encode(),
            headers={"Content-Type": "application/json"})
        out.append(json.load(urllib.request.urlopen(request, timeout=600))["data"][0]["embedding"])
    return torch.tensor(out, dtype=torch.float32)


def main():
    settings = json.loads((OUTPUT / "validation.json").read_text())
    if not settings["passed"] or (settings["repo"], settings["file"], settings["pooling"]) != (GGUF_REPO, GGUF_FILE, "last"):
        raise RuntimeError("No passing validation for these producer settings")
    folder = Path(hf_hub_download(THETA, "preprocessing/lape_config.json", revision=THETA_REVISION)).parent
    assert json.loads((folder / "lape_config.json").read_text())["layer_prompt"] == LAYER_PROMPT
    store = LAPEStore(folder)
    strings = sorted({layer_string(k, tuple(v.shape)) for n in load() for k, v in n.state.items()})
    process = serve()
    try:
        probe = random.Random(1).sample(sorted(store.index), SAMPLE)
        reference = store.lookup(probe)
        raw = embed([LAYER_PROMPT + s for s in probe])
        sims = [torch.nn.functional.cosine_similarity(prepare_lape(r, DIM).float(), reference[s].float(), dim=0).item()
                for r, s in zip(raw, probe, strict=True)]
        check = {"sample": SAMPLE, "mean_cosine": sum(sims) / len(sims), "min_cosine": min(sims)}
        check["passed"] = check["mean_cosine"] >= MEAN_MIN and check["min_cosine"] >= WORST_MIN
        print(json.dumps(check), flush=True)
        if not check["passed"]:
            raise RuntimeError("The producer no longer reproduces Theta's stored LAPE vectors")
        vectors = embed([LAYER_PROMPT + s for s in strings])
    finally:
        process.terminate()
        process.wait()
    save_file({"embeddings": vectors}, OUTPUT / "cold-attention.safetensors")
    (OUTPUT / "cold-attention.json").write_text(json.dumps(strings, indent=1) + "\n")
    (OUTPUT / "cold-attention-check.json").write_text(json.dumps(check, indent=1) + "\n")
    print(f"{len(strings)} strings embedded", flush=True)


if __name__ == "__main__":
    main()
