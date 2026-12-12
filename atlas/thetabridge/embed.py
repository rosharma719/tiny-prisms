"""Theta embeddings of Track B/C checkpoints: released Theta-200M (frozen) and a randomly initialized
Theta of the same architecture (control). The embedding is the encoder's posterior mean averaged over
all valid weight tokens, the convention of `weightspacelabs/theta-embeddings`.

    PYTHONPATH=. runs/emergence/theta-env/bin/python -m atlas.thetabridge.embed --set discovery
"""

import argparse
from time import process_time

import numpy as np
import pyarrow.parquet as pq
import torch
from theta import WeightSpacePipeline
from theta.modeling import ThetaModel

from ..stage9.extended import save
from ..stage9.model import Reasoner
from ..trackc.forecast import OUTPUT, confirmation_runs, discovery_runs
from .lape import THETA, THETA_REVISION, lape_for, load

RANDOM_SEED = 95_000


def embedding(pipe, model, lape):
    windows = pipe.prepare_state(dict(model.state_dict()), lape)
    latents = pipe.encode(model, lape=lape).latents
    valid = [latent[window.mask.any(-1)] for latent, window in zip(latents, windows)]
    return torch.cat(valid).float().mean(0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--set", choices=("discovery", "confirmation"), required=True)
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    released = WeightSpacePipeline.from_pretrained(THETA, revision=THETA_REVISION, local_files_only=True)
    control = WeightSpacePipeline.from_pretrained(THETA, revision=THETA_REVISION, local_files_only=True)
    torch.manual_seed(RANDOM_SEED)
    control.model = ThetaModel(released.model.config).eval()
    assert not torch.equal(next(control.model.parameters()), next(released.model.parameters()))
    table = load("stage9")
    runs = {r.run_id: r for r in (discovery_runs() if args.set == "discovery" else confirmation_runs())}
    keys = [(r["run_id"], r["step"]) for r in
            pq.read_table(OUTPUT / f"features_{args.set}.parquet", columns=["run_id", "step"]).to_pylist()]
    path = OUTPUT / f"theta_{args.set}.parquet"
    rows, start = [], process_time()
    for index, (run_id, step) in enumerate(keys):
        run = runs[run_id]
        model = Reasoner(run.width)
        model.load_state_dict(torch.load(run.checkpoints[step], weights_only=True)["model"])
        model.eval()
        lape = lape_for(model, table)
        for encoder, pipe in (("theta", released), ("theta_random", control)):
            rows.append({"run_id": run_id, "step": step, "encoder": encoder,
                         "embedding": embedding(pipe, model, lape).numpy().astype(np.float64).tolist()})
        if index % 25 == 0:
            print(f"{index + 1}/{len(keys)} checkpoints, {process_time() - start:.0f} CPU s", flush=True)
            save(path, rows)
    save(path, rows)
    print(f"done: {len(keys)} checkpoints x 2 encoders, {process_time() - start:.0f} CPU s", flush=True)


if __name__ == "__main__":
    main()
