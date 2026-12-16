"""Diagnose latent execution in prh.py checkpoints, separating five failure sources.

    python -m atlas.stitch.diagnose g/*.pt --out g/diagnose.json

1. sufficiency : fresh linear / MLP probes trained on the frozen encoder recover x?
2. fidelity    : distance from predicted latent h_k to the encoding of the true state e_k,
                 normalized by the mean distance between encodings of unrelated states;
                 nearest-neighbour retrieval of e_k among the batch's true encodings.
3. readout     : a fresh decoder trained on *predicted* latents (k=1..8) vs the network's own
                 decoder and the encoder-trained probe, on held-out sequences.
4. collapse    : effective rank, top-10% variance share and normalized pairwise distance, for
                 encoder states and for predicted states after 8 operations.
5. drift       : compounded error at each k against the one-step error from the true encoding
                 (T(e_{k-1}) vs e_k); compounding shows as compounded >> one-step.
6. per-op      : one step per operation, predicted vs true effective rank, so the natural contraction of
                 lossy operations (sort, prefix-max, pointer-chase, rank) is not mistaken for collapse.
All quantities use the training operation set (main ops 0-7) and fixed evaluation seeds.
"""
import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from atlas.stitch.prh import K, LAT, OPSETS, V, batched_apply, load

KS = range(1, 9)


def rollout(net, x, seqs):
    """Return lists of predicted latents, true encodings and true states for k=0..len."""
    h, y = net.encode(x), x
    hs, es, ys = [h], [h], [x]
    for t in range(seqs.shape[1]):
        y = batched_apply(y, seqs[:, t])
        h = net.transition(h, seqs[:, t])
        hs.append(h), es.append(net.encode(y)), ys.append(y)
    return hs, es, ys


def probe(kind):
    if kind == "linear":
        return nn.Linear(LAT, K * V)
    return nn.Sequential(nn.Linear(LAT, 512), nn.GELU(), nn.Linear(512, 512), nn.GELU(), nn.Linear(512, K * V))


def fit(model, batches, steps, dev):
    model = model.to(dev)
    opt = torch.optim.Adam(model.parameters(), 1e-3)
    for i in range(steps):
        z, y = batches(i)
        loss = F.cross_entropy(model(z.flatten(1)).view(-1, V), y.flatten())
        opt.zero_grad(), loss.backward(), opt.step()
    return model.eval().requires_grad_(False)


def exact(model_or_net, z, y, own=False):
    logits = model_or_net.decode(z) if own else model_or_net(z.flatten(1)).view(len(z), K, V)
    return (logits.argmax(-1) == y).all(-1).float().mean().item()


def geometry(z):
    z = z.flatten(1).double()
    c = z - z.mean(0)
    ev = torch.linalg.eigvalsh(c.T @ c / (len(z) - 1)).clamp_min(0).flip(0)
    p = ev / ev.sum()
    erank = torch.exp(-(p[p > 0] * p[p > 0].log()).sum()).item()
    top = p[: max(1, len(p) // 10)].sum().item()
    d = torch.cdist(z[:512], z[:512])
    return {"effective_rank": erank, "top10pct_var": top,
            "pairwise_over_norm": (d.sum() / (512 * 511)).item() / z.norm(dim=1).mean().item()}


INVERTIBLE = {1, 2, 4, 7}  # reverse, rotate, increment, adjacent swap; 0 sort, 3 prefix-max, 5 pointer-chase, 6 rank lose information


@torch.no_grad()
def per_op(net, x, scale, dev):
    """One step from a fresh encoding, per operation: is predicted contraction beyond the operation's own?"""
    rows = []
    for op in OPSETS["main"]:
        y = batched_apply(x, torch.full((len(x),), op, device=dev))
        h, e = net.transition(net.encode(x), op), net.encode(y)
        nn_idx = torch.cdist(h[:1024].flatten(1), e[:1024].flatten(1)).argmin(1)
        gp, gt = geometry(h), geometry(e)
        rows.append({"op": op, "invertible": op in INVERTIBLE,
                     "distinct_outputs": len(torch.unique(y, dim=0)) / len(y),
                     "err": (h - e).pow(2).flatten(1).sum(1).mean().item() / scale,
                     "retrieval": (y[:1024][nn_idx] == y[:1024]).all(-1).float().mean().item(),
                     "own_decoder": exact(net, h, y, own=True),
                     "erank_pred": gp["effective_rank"], "erank_true": gt["effective_rank"],
                     "erank_ratio": gp["effective_rank"] / gt["effective_rank"]})
    return rows


def diagnose(path, dev, probe_steps):
    net, ck = load(path, dev)
    ops = torch.tensor(OPSETS["main"], device=dev)
    gen = torch.Generator(device=dev).manual_seed(4242)

    def rand_x(n):
        return torch.randint(0, V, (n, K), device=dev, generator=gen)

    def rand_seq(n, k):
        return ops[torch.randint(0, len(ops), (n, k), device=dev, generator=gen)]

    out = {"file": str(path), "arch": ck["arch"], "objective": ck["objective"]}
    with torch.no_grad():
        xt, st = rand_x(4096), rand_seq(4096, 8)
        hs, es, ys = rollout(net, xt, st)

    # 1. sufficiency
    def enc_batches(_):
        with torch.no_grad():
            x = rand_x(512)
            return net.encode(x), x
    probes = {kind: fit(probe(kind), enc_batches, probe_steps, dev) for kind in ("linear", "mlp")}
    with torch.no_grad():
        out["sufficiency"] = {"own_decoder": exact(net, es[0], xt, own=True),
                              **{f"{k}_probe": exact(m, es[0], xt) for k, m in probes.items()}}

    # 3. readout robustness: decoder trained on predicted latents
    def pred_batches(i):
        with torch.no_grad():
            k = 1 + i % 8
            x, s = rand_x(512), rand_seq(512, k)
            h, _, y = rollout(net, x, s)
            return h[-1], y[-1]
    pred_probe = fit(probe("mlp"), pred_batches, probe_steps, dev)

    # 2, 4, 5
    with torch.no_grad():
        e_all = torch.stack(es[1:])  # [8, B, K, D]
        scale = (es[0] - es[0].roll(1, 0)).pow(2).flatten(1).sum(1).mean().item()
        rows = []
        for k in KS:
            h, e, y = hs[k], es[k], ys[k]
            one = net.transition(es[k - 1], st[:, k - 1])
            nn_idx = torch.cdist(h[:1024].flatten(1), e[:1024].flatten(1)).argmin(1)
            # Lossy operations map many inputs to one state: retrieving any identical state counts.
            hit = (y[:1024][nn_idx] == y[:1024]).all(-1)
            rows.append({
                "k": k,
                "compounded_err": (h - e).pow(2).flatten(1).sum(1).mean().item() / scale,
                "one_step_err": (one - e).pow(2).flatten(1).sum(1).mean().item() / scale,
                "cosine": F.cosine_similarity(h.flatten(1), e.flatten(1)).mean().item(),
                "retrieval": hit.float().mean().item(),
                "own_decoder": exact(net, h, y, own=True),
                "encoder_probe": exact(probes["mlp"], h, y),
                "predicted_probe": exact(pred_probe, h, y),
                "own_decoder_on_true_encoding": exact(net, e, y, own=True),
            })
        out["per_k"] = rows
        out["per_op"] = per_op(net, rand_x(4096), scale, dev)
        out["geometry"] = {"encoder": geometry(es[0]), "predicted_k8": geometry(hs[8]),
                           "true_encoding_k8": geometry(e_all[-1])}
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoints", nargs="+")
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--probe-steps", type=int, default=3000)
    a = p.parse_args()
    results = []
    for path in a.checkpoints:
        r = diagnose(Path(path), a.device, a.probe_steps)
        results.append(r)
        Path(a.out).write_text(json.dumps(results, indent=1))
        s, g = r["sufficiency"], r["geometry"]
        print(f"\n{r['arch']}-{r['objective']}: own {s['own_decoder']:.3f} linear {s['linear_probe']:.3f} "
              f"mlp {s['mlp_probe']:.3f} | erank enc {g['encoder']['effective_rank']:.1f} "
              f"pred8 {g['predicted_k8']['effective_rank']:.1f}", flush=True)
        print("  k  comp  1step   cos  retr | own  encP  predP  own@true", flush=True)
        for q in r["per_k"]:
            print(f"  {q['k']}  {q['compounded_err']:.3f} {q['one_step_err']:.3f} {q['cosine']:.2f} "
                  f"{q['retrieval']:.2f} | {q['own_decoder']:.2f} {q['encoder_probe']:.2f} "
                  f"{q['predicted_probe']:.2f}  {q['own_decoder_on_true_encoding']:.2f}", flush=True)
        print_per_op(r)


def print_per_op(r):
    print("  op inv distinct   err  retr  own  erank pred/true", flush=True)
    for q in r["per_op"]:
        print(f"  {q['op']}  {'y' if q['invertible'] else 'n'}   {q['distinct_outputs']:.3f}  {q['err']:.3f} "
              f"{q['retrieval']:.2f} {q['own_decoder']:.2f}  {q['erank_pred']:.1f}/{q['erank_true']:.1f}", flush=True)


if __name__ == "__main__":
    main()
