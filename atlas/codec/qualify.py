"""Qualify the PyTorch port of the 36 census graph processors against their native (JAX) execution.

Every codec arm and compression baseline executes teachers through the torch port
(atlas.census.simulator.embed / census_loop, atlas.census.dynamics.readout). Only BFS seed 0 was
qualified before. This checks all 36 graph networks on the captured dynamics-pilot probes
(16 support + 16 query Bellman-Ford graphs, 16 nodes; native states in float16):

  embed     relative error of the torch loop-0 state against the native one
  one_step  teacher-forced: census_loop(native z_t) vs native z_{t+1}, 1 - R^2 per loop, mean over loops
  rollout   torch from its own z_0 for 8 loops vs native states, 1 - R^2 per loop (max over loops)
  decisions agreement of torch read-out decisions with the native decisions, after every loop and loop 8

Two steps, because inputs come from upstream's own model_inputs (numpy, run in the JAX env):
    PYTHONPATH=runs/census/src/cold-attention:. runs/census/jax-env/bin/python -m atlas.codec.qualify inputs
    runs/emergence/theta-env/bin/python -m atlas.codec.qualify check
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ZOO = Path("runs/census/cold-attention")
TRAJ = Path("runs/census/trajectories")
OUT = Path("runs/codec")
KEYS = ("A", "adj", "pos", "s1", "m")
SPLITS = ("support", "query")


def inputs():
    from witness_clrs import data as D
    from witness_clrs import weights as W

    probes = np.load(TRAJ / "probes.npz")
    index = json.loads((TRAJ / "index.json").read_text())
    arrays, configs = {}, {}
    for entry in index:
        _, cfg = W.load(ZOO / entry["name"])
        for split in SPLITS:
            d = {k.split("/", 1)[1]: probes[k] for k in probes.files if k.startswith(split + "/")}
            x = D.model_inputs(cfg["model"], d, np.arange(len(d["n"])))
            missing = [k for k in KEYS if k not in x]
            if missing:
                raise SystemExit(f"{entry['name']}: model_inputs lacks {missing}; keys {sorted(x)}")
            for k in KEYS:
                arrays[f"{entry['name']}/{split}/{k}"] = np.asarray(x[k], np.float32)
        configs[entry["name"]] = {k: cfg["model"].get(k) for k in ("block", "positions", "self_loops")}
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "probe-inputs.npz", **arrays)
    (OUT / "probe-configs.json").write_text(json.dumps(configs, indent=1))
    print("wrote", len(index), "networks;", sorted({json.dumps(c) for c in configs.values()}))


def check():
    import torch
    from safetensors.numpy import load_file

    from atlas.census.dynamics import decide, readout
    from atlas.census.simulator import census_loop, embed

    torch.set_grad_enabled(False)
    raw = np.load(OUT / "probe-inputs.npz")
    index = json.loads((TRAJ / "index.json").read_text())
    rows = []
    for entry in index:
        name = entry["name"]
        flat = load_file(ZOO / name / "model.safetensors")
        t = {k: torch.from_numpy(np.asarray(v, np.float32)) for k, v in flat.items()}
        head = {k: v for k, v in t.items() if not k.startswith("blk/")}
        blk = {k[4:]: v for k, v in t.items() if k.startswith("blk/")}
        net = type("N", (), {"head": head})()
        cap = np.load(TRAJ / entry["file"])
        row = {"name": name, "task": entry["task"], "params_block": int(sum(v.numel() for v in blk.values()))}
        agree_all = agree_last = total_all = total_last = 0
        embed_err, one, roll = [], [], []
        for split in SPLITS:
            x = {k: torch.from_numpy(raw[f"{name}/{split}/{k}"]) for k in KEYS}
            native = torch.from_numpy(cap[f"{split}/z"].astype(np.float32))  # B, 9, D, N, N
            var = native.var(dim=(0, 2, 3, 4), unbiased=False).clamp_min(1e-8)  # per loop
            z = embed(head, x)
            embed_err.append(((z - native[:, 0]).norm() / native[:, 0].norm()).item())
            for loop in range(8):
                nxt = census_loop(blk, native[:, loop], x["m"])
                one.append((((nxt - native[:, loop + 1]) ** 2).mean() / var[loop + 1]).item())
            for loop in range(8):
                z = census_loop(blk, z, x["m"])
                roll.append((((z - native[:, loop + 1]) ** 2).mean() / var[loop + 1]).item())
                for out_name, kind in entry["outputs"]:
                    want = torch.from_numpy(cap[f"{split}/{out_name}"][:, loop]).long()
                    got = decide(readout(net, z, kind, out_name), kind)
                    ok, n = int((got == want).sum()), want.numel()
                    agree_all, total_all = agree_all + ok, total_all + n
                    if loop == 7:
                        agree_last, total_last = agree_last + ok, total_last + n
        row.update(embed_rel_err=max(embed_err), one_step=float(np.mean(one)), one_step_max=max(one),
                   rollout_max=max(roll), agree_all_loops=agree_all / total_all, agree_loop8=agree_last / total_last)
        rows.append(row)
        print(f"{name:42s} block {row['params_block']:7d}  embed {row['embed_rel_err']:.1e}  "
              f"1step {row['one_step']:.1e}  roll {row['rollout_max']:.1e}  "
              f"agree {row['agree_all_loops']:.4f} / L8 {row['agree_loop8']:.4f}", flush=True)
    (OUT / "qualify.json").write_text(json.dumps(rows, indent=1))
    bad = [r["name"] for r in rows if r["agree_all_loops"] < 0.999]
    print(f"\n{len(rows) - len(bad)}/{len(rows)} networks agree on >=99.9% of native decisions (all loops)")
    if bad:
        print("below:", bad)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["inputs", "check"])
    {"inputs": inputs, "check": check}[p.parse_args().step]()
