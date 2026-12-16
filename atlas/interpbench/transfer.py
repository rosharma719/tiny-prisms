"""Counterfactual-state prediction on a released InterpBench transformer: direct recomputation, ordinary
transfer, and intervention-operator transfer, judged by the target model's own frozen downstream layers.

Target: InterpBench case 7 (token histogram: each position's output is how often its token occurs), the
released SIIT model (2 layers, width 17, BOS + 9 tokens over {a, b, c}). Sources: a second case-7 model trained
locally with the published hyperparameters (seed 2), and the released case 18 model (classify each token as
rare / common / frequent; width 26).

An edit replaces the token at one position of a base sequence with a donor sequence's token there. A method must
predict the target's hidden state at a site (layer-0 residual output, or the residual after layer-0 attention)
for the edited input; the target's frozen downstream computation reads it, and the prediction is exact when all
9 outputs equal the target's real outputs on the edited input. Two-edit sequences chain two such edits.

Methods, given n observed target sequences (input and site state) and nothing else from the target:
- direct: ridge (linear or quadratic one-hot features) or an MLP from the edited input to the target state;
- transfer: an MLP pretrained on a source (input -> source state), then its head refit by ridge on the n target
  pairs, or all its weights fine-tuned from that head;
- source-direct-aligned: the source's own exact state for the edited input, mapped into the target through the
  affine alignment below (separates recomputation transfer from operator transfer);
- operator: an edit operator (base state, donor state, edited position) -> edited state learned on the source from
  source interventions only, carried into the target by affine ridge maps fitted on the n paired passive
  same-input states (source and target run on the same n inputs). At test it receives the target's base and donor
  states, not the edited input. Two edits are a rollout of the operator in source coordinates.
Controls: copy the base state; operator with shuffled alignment pairs; operator trained on the target's own
interventions (ceiling, privileged). No method receives token identities, object groups or action labels; donors and
positions are drawn at random, so the intervention set does not encode a grouping.

    PYTHONPATH=<interpbench>/stub <interpbench>/env/bin/python -m atlas.interpbench.transfer
"""

import argparse
import json
import pickle
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

IB = Path.home() / "Desktop/Code/new-ml-ideas/runs/interpbench"
SITES = {"post0": "blocks.0.hook_resid_post", "mid0": "blocks.0.hook_resid_mid"}
NS = (16, 32, 64, 128, 256, 512, 1024)
L = 10  # BOS + 9 tokens
TOKENS = (2, 3, 4)  # a, b, c in the case encoders; 0 is BOS


# ------------------------------------------------------------------------------------------- models
def load(folder, weights=None):
    from transformer_lens import HookedTransformer, HookedTransformerConfig

    suffix = "" if weights is None else f"_{weights}"
    cfg = pickle.load(open(folder / f"ll_model_cfg{suffix}.pkl", "rb"))
    cfg = cfg.to_dict() if isinstance(cfg, HookedTransformerConfig) else dict(cfg)
    cfg = HookedTransformerConfig.from_dict({**cfg, "device": "cpu", "n_devices": 1})
    model = HookedTransformer(cfg)
    model.load_state_dict(torch.load(folder / f"ll_model{suffix}.pth", map_location="cpu"))
    model.eval().requires_grad_(False)
    return model


def all_inputs():
    grid = np.array(np.meshgrid(*[TOKENS] * (L - 1), indexing="ij")).reshape(L - 1, -1).T
    return torch.from_numpy(np.concatenate([np.zeros((len(grid), 1), int), grid], 1))


@torch.no_grad()
def states(model, x, site, batch=4096):
    out = []
    for b in range(0, len(x), batch):
        _, cache = model.run_with_cache(x[b:b + batch], names_filter=SITES[site])
        out.append(cache[SITES[site]])
    return torch.cat(out).numpy().astype(np.float64)


@torch.no_grad()
def outputs(model, x, batch=4096):
    return torch.cat([model(x[b:b + batch]).argmax(-1) for b in range(0, len(x), batch)])[:, 1:].numpy()


@torch.no_grad()
def read(model, site, h, x, batch=4096):
    """The model's outputs at positions 1..9 when its state at `site` is replaced by h [B, L, d]."""
    res = []
    for b in range(0, len(h), batch):
        hb = torch.from_numpy(h[b:b + batch]).float()
        hook = lambda act, hook: hb
        res.append(model.run_with_hooks(x[b:b + batch], fwd_hooks=[(SITES[site], hook)]).argmax(-1))
    return torch.cat(res)[:, 1:].numpy()


# ------------------------------------------------------------------------------------------- regressors
def onehot(x):
    x = np.asarray(x)[:, 1:]
    return np.concatenate([(x == t).astype(float) for t in TOKENS], 1)  # [B, 27]


def quadratic(x):
    f = onehot(x)
    iu = np.triu_indices(f.shape[1], 1)
    return np.concatenate([f, (f[:, :, None] * f[:, None, :])[:, iu[0], iu[1]]], 1)


def ridge(a, y, rel):
    """Centered ridge in dual form (n may be far below the feature count); returns predict(a')."""
    ma, my = a.mean(0), y.mean(0)
    A, Y = a - ma, y - my
    K = A @ A.T
    lam = rel * np.trace(K) / max(1, len(K)) + 1e-6
    coef = A.T @ np.linalg.solve(K + lam * np.eye(len(K)), Y)
    return lambda q: (q - ma) @ coef + my


class MLP(nn.Module):
    def __init__(self, inp, out, width=64):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(inp, width), nn.GELU(), nn.Linear(width, width), nn.GELU())
        self.head = nn.Linear(width, out)

    def forward(self, x):
        return self.head(self.body(x))


def fit_mlp(model, x, y, steps, lr, seed, params=None):
    g = torch.Generator().manual_seed(seed)
    x, y = torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
    scale = y.var(0).mean().clamp_min(1e-8)
    opt = torch.optim.AdamW(params if params is not None else model.parameters(), lr=lr, weight_decay=0.01)
    for _ in range(steps):
        idx = torch.randint(len(x), (min(64, len(x)),), generator=g)
        loss = F.mse_loss(model(x[idx]), y[idx]) / scale
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model


def predict(model, x):
    with torch.no_grad():
        return model(torch.tensor(x, dtype=torch.float32)).double().numpy()


# ------------------------------------------------------------------------------------------- the edit operator
class Operator(nn.Module):
    """(base state, donor state, edited position) -> edited state, applied identically at every position p: it sees
    base[p], donor[p], base[j], donor[j], [p == j] and the base's mean over positions, and adds a change to base[p].
    No token identities or groups; the shared per-position map is the only structural assumption."""

    def __init__(self, d, width=128):
        super().__init__()
        self.d = d
        self.net = nn.Sequential(nn.Linear(5 * d + 1, width), nn.GELU(), nn.Linear(width, width), nn.GELU(),
                                 nn.Linear(width, d))

    def forward(self, base, donor, pos):
        B, n, d = base.shape
        at = torch.arange(B)
        bj, dj = base[at, pos][:, None].expand(-1, n, -1), donor[at, pos][:, None].expand(-1, n, -1)
        flag = (torch.arange(n)[None] == pos[:, None]).float()[..., None]
        ctx = base.mean(1, keepdim=True).expand(-1, n, -1)
        return base + self.net(torch.cat([base, donor, bj, dj, ctx, flag], -1))


def fit_operator(H, X, pool, count, steps, seed):
    """Train on `count` random single edits among inputs `pool` of one model with states H [N, L, d]."""
    rng = np.random.default_rng(seed)
    index = {tuple(r): i for i, r in enumerate(X.tolist())}
    i, k = rng.choice(pool, count), rng.choice(pool, count)
    j = rng.integers(1, L, count)
    e = np.array([index[tuple(np.where(np.arange(L) == jj, X[kk], X[ii]))] for ii, kk, jj in zip(i, k, j)])
    mu, sd = H.reshape(-1, H.shape[-1]).mean(0), H.reshape(-1, H.shape[-1]).std(0) + 1e-6
    z = lambda a: torch.tensor((a - mu) / sd, dtype=torch.float32)
    op = Operator(H.shape[-1])
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(op.parameters(), lr=1e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    g = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        b = torch.randint(count, (256,), generator=g).numpy()
        loss = F.mse_loss(op(z(H[i[b]]), z(H[k[b]]), torch.from_numpy(j[b])), z(H[e[b]]))
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

    def apply(base, donor, pos):
        with torch.no_grad():
            out = op(z(base), z(donor), torch.from_numpy(np.asarray(pos))).double().numpy()
        return out * sd + mu
    return apply


def align(a, b, rel=0.01):
    """Affine ridge map between per-position state vectors a [n, L, da] -> b [n, L, db] (shared over positions)."""
    A, B = a.reshape(-1, a.shape[-1]), b.reshape(-1, b.shape[-1])
    ma, mb = A.mean(0), B.mean(0)
    Ac = A - ma
    lam = rel * np.trace(Ac.T @ Ac) / Ac.shape[1] + 1e-6
    W = np.linalg.solve(Ac.T @ Ac + lam * np.eye(Ac.shape[1]), Ac.T @ (B - mb))
    return (lambda q: (q - ma) @ W + mb), W


# ------------------------------------------------------------------------------------------- experiment
def queries(X, pool, count, seed):
    """Single edits (base, donor, position, edited) and two-edit chains (second position from the same donor)."""
    rng = np.random.default_rng(seed)
    index = {tuple(r): i for i, r in enumerate(X.tolist())}
    rows = []
    while len(rows) < count:
        i, k = rng.choice(pool, 2, replace=False)
        diff = np.where(X[i] != X[k])[0]
        if len(diff) < 2:
            continue
        j1, j2 = rng.choice(diff, 2, replace=False)
        x1 = X[i].copy(); x1[j1] = X[k, j1]
        x2 = x1.copy(); x2[j2] = X[k, j2]
        rows.append((i, k, j1, index[tuple(x1)], j2, index[tuple(x2)]))
    return np.array(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--sites", nargs="+", default=list(SITES))
    parser.add_argument("--queries", type=int, default=2048)
    parser.add_argument("--operator-edits", type=int, default=40_000)
    parser.add_argument("--operator-steps", type=int, default=4000)
    parser.add_argument("--sources", nargs="+", default=["case7_seed2=seed2/ll_models/7:610", "case18_released=released/18"],
                        help="name=folder under runs/interpbench[:weights suffix]")
    parser.add_argument("--ns", nargs="+", type=int, default=list(NS))
    parser.add_argument("--out", type=Path, default=IB / "transfer.json")
    args = parser.parse_args()
    torch.set_num_threads(1)
    started = perf_counter()
    target = load(IB / "released/7")
    sources = {}
    for spec in args.sources:
        name, where = spec.split("=")
        folder, _, weights = where.partition(":")
        sources[name] = load(IB / folder, weights or None)
    X = all_inputs()
    Xn = X.numpy()
    # Guard: a source trained on the target's own task must actually implement it. Upstream training saves only
    # the final epoch, so a run that diverged after its best epoch would otherwise be used silently.
    reference = outputs(target, X)
    for name, model in sources.items():
        if name.startswith("case7"):
            agree = float((outputs(model, X) == reference).all(1).mean())
            print(f"{name}: agrees with released case 7 on {agree:.4f} of all inputs", flush=True)
            if agree < 0.99:
                raise SystemExit(f"{name} is not a qualified case-7 model ({agree:.4f} < 0.99); not running the comparison")
    rng = np.random.default_rng(0)
    order = rng.permutation(len(X))
    obs_pool, source_pool, query_pool = order[:4096], order[4096:14096], order[14096:]
    Q = queries(Xn, query_pool, args.queries, 1)
    base, donor, j1, e1, j2, e2 = Q.T
    want1, want2 = outputs(target, X[e1]), outputs(target, X[e2])
    out_base, out_donor = outputs(target, X[base]), outputs(target, X[donor])
    active1 = (want1 != out_base).any(1) & (want1 != out_donor).any(1)
    active2 = (want2 != out_base).any(1) & (want2 != out_donor).any(1)
    report = {"settings": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              "revision": (IB / "revision.txt").read_text().strip(),
              "target_accuracy_on_queries": None, "active_share": [float(active1.mean()), float(active2.mean())],
              "rows": []}

    def score(site, pred1, pred2=None):
        y1 = read(target, site, pred1, X[e1])
        r = {"single": float((y1 == want1).all(1).mean()), "single_active": float((y1 == want1).all(1)[active1].mean())}
        if pred2 is not None:
            y2 = read(target, site, pred2, X[e2])
            r |= {"double": float((y2 == want2).all(1).mean()), "double_active": float((y2 == want2).all(1)[active2].mean())}
        return r

    for site in args.sites:
        Ht = states(target, X, site)
        Hs = {name: states(m, X, site) for name, m in sources.items()}
        d = Ht.shape[-1]
        # Sanity: replacing the target's state by its own true edited state reproduces its outputs exactly.
        report[f"identity_{site}"] = score(site, Ht[e1], Ht[e2])
        report[f"copy_base_{site}"] = score(site, Ht[base], Ht[base])
        t0 = perf_counter()
        native_op = fit_operator(Ht, Xn, source_pool, args.operator_edits, args.operator_steps, 5)
        report[f"native_operator_{site}"] = score(site, native_op(Ht[base], Ht[donor], j1),
                                                  native_op(native_op(Ht[base], Ht[donor], j1), Ht[donor], j2))
        ops = {name: fit_operator(H, Xn, source_pool, args.operator_edits, args.operator_steps, 5) for name, H in Hs.items()}
        pre = {}
        for name, H in Hs.items():  # ordinary transfer: input -> source state, pretrained on the source pool
            torch.manual_seed(7)
            pre[name] = fit_mlp(MLP(27, L * H.shape[-1]), onehot(Xn[source_pool]), H[source_pool].reshape(len(source_pool), -1),
                                3000, 3e-3, 7)
        print(site, "operators and pretraining", f"{perf_counter() - t0:.0f}s", json.dumps(report[f"native_operator_{site}"]),
              flush=True)

        for seed in args.seeds:
            pick = np.random.default_rng(100 + seed).permutation(obs_pool)
            for n in args.ns:
                s = pick[:n]
                row = lambda method, source=None, **r: report["rows"].append(
                    {"site": site, "seed": seed, "n": n, "method": method, "source": source, **r})
                yt = Ht[s].reshape(n, -1)
                for feats, fname in ((onehot, "linear"), (quadratic, "quadratic")):
                    for rel in (0.1, 0.01):
                        f = ridge(feats(Xn[s]), yt, rel)
                        row(f"direct_{fname}_{rel:g}", **score(site, f(feats(Xn[e1])).reshape(-1, L, d), f(feats(Xn[e2])).reshape(-1, L, d)))
                torch.manual_seed(seed)
                mlp = fit_mlp(MLP(27, L * d), onehot(Xn[s]), yt, 600, 3e-3, seed)
                row("direct_mlp", **score(site, predict(mlp, onehot(Xn[e1])).reshape(-1, L, d),
                                          predict(mlp, onehot(Xn[e2])).reshape(-1, L, d)))
                for name, H in Hs.items():
                    # Ordinary transfer: refit the head by ridge on the source-pretrained features, then fine-tune.
                    phi = lambda x: predict(pre[name].body, onehot(x))
                    for rel in (0.1, 0.01):
                        f = ridge(phi(Xn[s]), yt, rel)
                        row(f"transfer_head_{rel:g}", name, **score(site, f(phi(Xn[e1])).reshape(-1, L, d), f(phi(Xn[e2])).reshape(-1, L, d)))
                    tuned = MLP(27, L * d)
                    tuned.body.load_state_dict(pre[name].body.state_dict())
                    f = ridge(phi(Xn[s]), yt, 0.1)
                    with torch.no_grad():  # initialize the head at the ridge solution
                        P = phi(Xn[s])
                        Wf = np.linalg.lstsq(np.c_[P, np.ones(n)], f(P), rcond=None)[0]
                        tuned.head.weight.copy_(torch.tensor(Wf[:-1].T)); tuned.head.bias.copy_(torch.tensor(Wf[-1]))
                    torch.manual_seed(seed)
                    tuned = fit_mlp(tuned, onehot(Xn[s]), yt, 300, 1e-3, seed)
                    row("transfer_finetune", name, **score(site, predict(tuned, onehot(Xn[e1])).reshape(-1, L, d),
                                                           predict(tuned, onehot(Xn[e2])).reshape(-1, L, d)))
                    # Alignment from n passive paired states; operator transport and its controls.
                    shuffled = np.random.default_rng(200 + seed).permutation(s)
                    for mode, ss in (("matched", s), ("shuffled", shuffled)):
                        to_src, _ = align(Ht[s], H[ss])
                        to_tar, W = align(H[ss], Ht[s])
                        a, b = to_src(Ht[base]), to_src(Ht[donor])
                        p1 = ops[name](a, b, j1)
                        p2 = ops[name](p1, b, j2)
                        pred1, pred2 = Ht[base] + (p1 - a) @ W, Ht[base] + (p2 - a) @ W
                        row(f"operator_{mode}", name, **score(site, pred1, pred2))
                        if mode == "matched":
                            row("source_direct_aligned", name, **score(site, to_tar(H[e1]), to_tar(H[e2])))
                args.out.write_text(json.dumps(report, indent=1))
                print(site, "seed", seed, "n", n, f"{perf_counter() - started:.0f}s", flush=True)
    report["seconds"] = perf_counter() - started
    args.out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
