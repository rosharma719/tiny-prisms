"""Compute-JEPA, second round: observation-preserving encoders, a meta-learning
rival, an input-only check, and runs over seeds and corpus sizes.

Encoders (all end in C code tokens of width D):
  neuronstat  the first-round encoder (jepa.NeuronEncoder): per-neuron averages
              over observations. Kept frozen as a baseline ("oldjepa").
  obs         one token per (observation, neuron) from the neuron's activation,
              attention across observations for each neuron (so a neuron's
              identity is kept across inputs), pooling over neurons into one
              token per observation that also carries the input and the
              network's own answer, then attention across observations.
  obsw        obs plus messages along the network's real weights, layer by
              layer, so the encoder sees how neurons feed each other.
  io          the meta-learning rival: one token per observed input and output
              of the program, no access to the network.

Objectives: recon (predict the network's output on a new input) and jepa
(predict a slowly updated copy of the encoder's view of the network on a new
input). Every method is read out by an independent decoder trained on frozen
features from training programs only, as in round one.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import jepa as v1
from .jepa import C, D, Decoder, InputEmbed, NetPool, Predictor, swap_tests, scratch_baseline
from .sadl import supply_loss, diagnostics
from .toyworld import DEVICE, H, L, V, all_inputs

N_IN = L * V
N = 2 * H + L * V


# ------------------------------------------------------------------ data
def episode(pool, nets, K, Q, g, need_w=False):
    n = len(nets)
    xs = pool.X[torch.randint(0, pool.X.shape[0], (n, K + Q), generator=g)]
    dev = pool.X.device
    A = torch.zeros(n, K + Q, N, device=dev)
    W = [torch.zeros(n, N_IN, H, device=dev), torch.zeros(n, H, H, device=dev), torch.zeros(n, H, N_IN, device=dev)] if need_w else None
    for s in sorted({s for s, _ in nets}):
        sel = [i for i, (ss, _) in enumerate(nets) if ss == s]
        ids = [nets[i][1] for i in sel]
        a, _ = pool.run(s, ids, xs[sel])
        A[sel] = a
        if need_w:
            b = pool.banks[s]
            for j, w in enumerate((b.w1, b.w2, b.w3)):
                ww = w[torch.as_tensor(ids)]
                W[j][sel] = ww / (ww.std((1, 2), keepdim=True) + 1e-6)
    y = torch.stack([pool.programs[p](xs[i]) for i, (_, p) in enumerate(nets)])
    return dict(cx=xs[:, :K], ca=A[:, :K], cy=y[:, :K], qx=xs[:, K:], qa=A[:, K:], qy=y[:, K:], W=W)


# ------------------------------------------------------------------ encoders
class Block(nn.Module):
    def __init__(self, layers=2):
        super().__init__()
        enc = nn.TransformerEncoderLayer(D, 4, 2 * D, dropout=0.0, batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(enc, layers, enable_nested_tensor=False)
        self.q = nn.Parameter(torch.randn(C, D) * 0.1)
        self.pool = nn.MultiheadAttention(D, 4, batch_first=True)
        self.ln = nn.LayerNorm(D)

    def forward(self, tok):
        h = self.tf(tok)
        code, _ = self.pool(self.q.expand(tok.shape[0], C, D), h, h)
        return self.ln(code)


class ObsEncoder(nn.Module):
    def __init__(self, use_weights):
        super().__init__()
        self.use_weights = use_weights
        self.inp = InputEmbed()
        self.yemb = InputEmbed()
        self.a = nn.Sequential(nn.Linear(2, D), nn.GELU(), nn.Linear(D, D))
        self.layer = nn.Embedding(3, D)
        self.out_id = nn.Embedding(N_IN, D)
        self.ctx = nn.Linear(D, D)
        if use_weights:
            self.in_unit = nn.Embedding(N_IN, D)
            self.msg = nn.ModuleList(nn.Sequential(nn.LayerNorm(D), nn.Linear(D, D)) for _ in range(3))
        self.across_k = nn.MultiheadAttention(D, 4, batch_first=True)
        self.ln_k = nn.LayerNorm(D)
        self.nq = nn.Parameter(torch.randn(2, D) * 0.1)
        self.npool = nn.MultiheadAttention(D, 4, batch_first=True)
        self.obs = nn.Linear(2 * D, D)
        self.block = Block()
        lid = torch.cat([torch.zeros(H), torch.ones(H), 2 * torch.ones(N_IN)]).long()
        self.register_buffer("lid", lid)

    def forward(self, b, x=None, acts=None, W=None):
        x = b["cx"] if x is None else x
        acts = b["ca"] if acts is None else acts
        W = b["W"] if W is None else W
        n, K, _ = acts.shape
        a = acts / (acts.abs().mean((1, 2), keepdim=True) + 1e-3)
        ex = self.inp(x)  # (n,K,D)
        t = self.a(torch.stack([a, (a > 0).float()], -1)) + self.layer(self.lid) + self.ctx(ex).unsqueeze(2)
        t = torch.cat([t[:, :, :2 * H], t[:, :, 2 * H:] + self.out_id.weight], 2)
        if self.use_weights:
            oh = F.one_hot(x, V).float().flatten(-2)  # (n,K,35)
            u = oh.unsqueeze(-1) * self.in_unit.weight  # (n,K,35,D)
            w1, w2, w3 = W
            h1 = t[:, :, :H] + self.msg[0](torch.einsum("nkid,nih->nkhd", u, w1) / math.sqrt(L))
            h2 = t[:, :, H:2 * H] + self.msg[1](torch.einsum("nkid,nih->nkhd", h1, w2) / math.sqrt(H))
            ho = t[:, :, 2 * H:] + self.msg[2](torch.einsum("nkid,nih->nkhd", h2, w3) / math.sqrt(H))
            t = torch.cat([h1, h2, ho], 2)
        # attention across observations, separately for each neuron
        tk = t.permute(0, 2, 1, 3).reshape(n * N, K, D)
        tk = tk + self.across_k(self.ln_k(tk), self.ln_k(tk), self.ln_k(tk))[0]
        t = tk.view(n, N, K, D).permute(0, 2, 1, 3).reshape(n * K, N, D)
        pooled, _ = self.npool(self.nq.expand(n * K, 2, D), t, t)
        o = self.obs(pooled.reshape(n, K, 2 * D))
        yk = acts[:, :, 2 * H:].view(n, K, L, V).argmax(-1)  # the network's own answer
        o = o + ex + self.yemb(yk)
        return self.block(o)


class IOEncoder(nn.Module):
    """Meta-learning rival: sees only (input, output) pairs of the program."""

    def __init__(self):
        super().__init__()
        self.inp = InputEmbed()
        self.yemb = InputEmbed()
        self.mlp = nn.Sequential(nn.Linear(D, 2 * D), nn.GELU(), nn.Linear(2 * D, D))
        self.block = Block(layers=3)

    def forward(self, b, x=None, y=None):
        x = b["cx"] if x is None else x
        y = b["cy"] if y is None else y
        return self.block(self.mlp(self.inp(x) + self.yemb(y)))


class StatEncoder(nn.Module):
    """Wraps the first-round encoder."""

    def __init__(self):
        super().__init__()
        self.e = v1.NeuronEncoder()

    def forward(self, b, x=None, acts=None, W=None):
        return self.e(b["cx"] if x is None else x, b["ca"] if acts is None else acts)


def make_encoder(kind):
    return dict(obs=lambda: ObsEncoder(False), obsw=lambda: ObsEncoder(True), io=IOEncoder, stat=StatEncoder)[kind]()


# ------------------------------------------------------------------ methods
class Method2(nn.Module):
    def __init__(self, enc, objective, supply_weight=0., supply_mode='sadl'):
        super().__init__()
        self.enc_kind, self.objective = enc, objective
        self.supply_weight, self.supply_mode = supply_weight, supply_mode
        self.enc = make_encoder(enc)
        self.pred = Predictor()
        if objective == "jepa":
            self.target = copy.deepcopy(self.enc).requires_grad_(False)
        else:
            self.head = nn.Linear(D, L * V)

    def code(self, b):
        return self.enc(b)

    def code_with_raw(self, b):
        # Capture the input to the last LayerNorm of the online encoder.
        # Avoid flattening slot identity into the sample axis.
        norm = self.enc.e.ln if self.enc_kind == 'stat' else self.enc.block.ln
        raw = []
        hook = norm.register_forward_pre_hook(lambda module, args: raw.append(args[0]))
        try:
            code = self.code(b)
        finally:
            hook.remove()
        return code, raw[0]

    @staticmethod
    def demand(z):
        return F.relu(1 - z.std(0)).mean()

    @torch.no_grad()
    def geometry(self, b):
        z, h = self.code_with_raw(b)
        def measure(a, c):
            loss, metrics = supply_loss(a, c, self.demand)
            return dict(H=diagnostics(a), Z=diagnostics(c), supply=float(loss),
                        **{k: float(v) for k, v in metrics.items()})
        return dict(mean_code=measure(h.mean(1), z.mean(1)),
                    slots=[measure(h[:, i], z[:, i]) for i in range(z.shape[1])])

    def target_latent(self, b):
        return F.layer_norm(self.target_raw(b), (D,))

    def target_raw(self, b):
        n, Q, _ = b["qx"].shape
        sub = dict(cx=b["qx"].reshape(n * Q, 1, L), ca=b["qa"].reshape(n * Q, 1, -1),
                   cy=b["qy"].reshape(n * Q, 1, L),
                   W=None if b["W"] is None else [w.repeat_interleave(Q, 0) for w in b["W"]])
        with torch.no_grad():
            t = self.target(sub).mean(1).view(n, Q, D)
        return t

    def loss(self, b):
        if self.objective == 'jepa' and self.supply_weight:
            code, raw = self.code_with_raw(b)
        else:
            code = self.code(b)
        p = self.pred(code, b["qx"])
        if self.objective == "recon":
            lg = self.head(p).view(*b["qx"].shape[:-1], L, V)
            return F.cross_entropy(lg.reshape(-1, V), b["qy"].reshape(-1))
        z = code.mean(1)
        var = self.demand(z)
        loss = F.smooth_l1_loss(p, self.target_latent(b)) + 0.1 * var
        if self.supply_weight:
            h = raw.mean(1)
            if self.supply_mode == 'sadl':
                correction, _ = supply_loss(h, z, self.demand)
            else:
                correction = self.demand(h)
            loss = loss + self.supply_weight * correction
        return loss

    @torch.no_grad()
    def ema(self, m=0.996):
        if self.objective == "jepa":
            for pt, po in zip(self.target.parameters(), self.enc.parameters()):
                pt.mul_(m).add_(po.detach(), alpha=1 - m)


def sample_K(g):
    return int(2 ** torch.randint(0, 6, (1,), generator=g).item())


def train(m, pool, nets, steps, bs, Q, log, seed, need_w, ckpt=None, ckpt_every=1000, time_only=0):
    """Train; with `ckpt`, save and resume model, optimiser, step and sampler
    state. With `time_only` > 0, run that many steps and return seconds/step."""
    import os
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=5e-4, weight_decay=0.01)
    start = 0
    if ckpt and os.path.exists(ckpt):
        st = torch.load(ckpt, map_location=DEVICE, weights_only=False)
        m.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); g.set_state(st["gen"]); start = st["step"]
        log(f"resumed at step {start}")
    t0 = time.time()
    for step in range(start, time_only or steps):
        if time_only and step == 10:
            t0 = time.time()  # skip warm-up
        batch = [nets[i] for i in torch.randint(0, len(nets), (bs,), generator=g)]
        loss = m.loss(episode(pool, batch, sample_K(g), Q, g, need_w))
        opt.zero_grad(); loss.backward(); opt.step(); m.ema()
        if step % 500 == 0 or step == steps - 1:
            log(f"step {step} loss {loss.item():.4f} ({time.time()-t0:.0f}s)")
        if ckpt and not time_only and (step + 1) % ckpt_every == 0:
            torch.save(dict(model=m.state_dict(), opt=opt.state_dict(), gen=g.get_state(), step=step + 1), ckpt + ".tmp")
            os.replace(ckpt + ".tmp", ckpt)
    if time_only:
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        return (time.time() - t0) / max(time_only - 10, 1)


def train_decoder(m, pool, nets, steps, bs, Q, log, seed, need_w):
    g = torch.Generator().manual_seed(seed + 101)
    m.requires_grad_(False).eval()
    dec = Decoder(D).to(DEVICE)
    opt = torch.optim.AdamW(dec.parameters(), lr=1e-3, weight_decay=0.01)
    for step in range(steps):
        batch = [nets[i] for i in torch.randint(0, len(nets), (bs,), generator=g)]
        b = episode(pool, batch, sample_K(g), Q, g, need_w)
        with torch.no_grad():
            f = m.pred(m.code(b), b["qx"])
        loss = F.cross_entropy(dec(f, b["qx"]).reshape(-1, V), b["qy"].reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
    log(f"decoder final loss {loss.item():.4f}")
    return dec


@torch.no_grad()
def evaluate(m, dec, pool, nets, Ks, Q, need_w, seed=7, chunk=48):
    g = torch.Generator().manual_seed(seed)
    res = {}
    for K in Ks:
        hit, tot, ex, cnt = 0, 0, 0, 0
        for c0 in range(0, len(nets), chunk):
            b = episode(pool, nets[c0:c0 + chunk], K, Q, g, need_w)
            pred = dec(m.pred(m.code(b), b["qx"]), b["qx"]).argmax(-1)
            hit += (pred == b["qy"]).sum().item(); tot += pred.numel()
            ex += (pred == b["qy"]).all(-1).sum().item(); cnt += pred.shape[0] * pred.shape[1]
        res[K] = dict(token_acc=hit / tot, exact=ex / cnt)
    return res


@torch.no_grad()
def swap(m, dec, pool, nets, K, Q, need_w, seed=11):
    g = torch.Generator().manual_seed(seed)
    nets = nets[:96]
    n = len(nets)
    b = episode(pool, nets, K, Q, g, need_w)
    code = m.code(b)
    perm = torch.roll(torch.arange(n), 1)
    while any(nets[i][1] == nets[perm[i]][1] for i in range(n)):
        perm = torch.randperm(n, generator=g)
    y_don = torch.stack([pool.programs[nets[perm[i]][1]](b["qx"][i]) for i in range(n)])
    differ = b["qy"] != y_don
    read = lambda c: dec(m.pred(c, b["qx"]), b["qx"]).argmax(-1)
    agree = lambda p, y: ((p == y) & differ).sum().item() / max(differ.sum().item(), 1)
    half = code.clone(); half[:, C // 2:] = code[perm][:, C // 2:]
    return dict(own=agree(read(code), b["qy"]), swap_donor=agree(read(code[perm]), y_don),
                swap_recipient=agree(read(code[perm]), b["qy"]),
                half_donor=agree(read(half), y_don), half_recipient=agree(read(half), b["qy"]))


def input_only_check(m, pool, nets, Q, need_w, log, steps=800, seed=5):
    """How much of the JEPA target can be predicted from the query input alone,
    against how much the trained predictor (code + input) explains."""
    g = torch.Generator().manual_seed(seed)
    probe = nn.Sequential(InputEmbed(), nn.Linear(D, 256), nn.GELU(), nn.Linear(256, D)).to(DEVICE)
    opt = torch.optim.Adam(probe.parameters(), lr=1e-3)
    for _ in range(steps):
        batch = [nets[i] for i in torch.randint(0, len(nets), (32,), generator=g)]
        b = episode(pool, batch, 1, Q, g, need_w)
        loss = F.mse_loss(probe(b["qx"]), m.target_latent(b))
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        batch = nets[:96]
        b = episode(pool, batch, 16, 16, g, need_w)
        t = m.target_latent(b)
        var = ((t - t.mean((0, 1))) ** 2).mean().item()
        r2_in = 1 - F.mse_loss(probe(b["qx"]), t).item() / var
        r2_pred = 1 - F.mse_loss(m.pred(m.code(b), b["qx"]), t).item() / var
        # share of target variance that differs between networks at the same input
        b2 = dict(b)
        b2["qx"] = b["qx"][:1].expand_as(b["qx"]).contiguous()
        a, _ = None, None
    log(f"input-only R2 {r2_in:.3f}, predictor R2 {r2_pred:.3f}")
    return dict(r2_input_only=r2_in, r2_predictor=r2_pred)


# ------------------------------------------------------------------ main
MIN_ACC = 0.99  # only implementations that compute their program exactly


def nets_for(pool, prog_ids, seeds):
    out = []
    for s in seeds:
        acc = pool.acc[s]
        size = pool.banks[s].w1.shape[0]
        out += [(s, p) for p in prog_ids if p < size and (acc is None or acc[p] >= MIN_ACC)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", default="toy45", help="toy45 or corpus")
    ap.add_argument("--n-train", type=int, default=35, help="corpus: number of training programs")
    ap.add_argument("--method", required=True, help="enc-objective, e.g. obs-recon, obsw-jepa, io-recon, stat-jepa")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--dec-steps", type=int, default=1500)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--Q", type=int, default=4)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--supply-weight", type=float, default=0.)
    ap.add_argument("--supply-mode", choices=["sadl", "upstream-var"], default="sadl")
    ap.add_argument("--frozen-steps", type=int, default=2000)
    ap.add_argument("--frozen-dec-steps", type=int, default=1500)
    ap.add_argument("--out", required=True)
    ap.add_argument("--corpus-dir", default="runs/computejepa", help="folder with corpus_bank.pt and corpus_split.json")
    ap.add_argument("--time-only", type=int, default=0, help="run this many steps, write seconds per step, exit")
    ap.add_argument("--ckpt-every", type=int, default=1000)
    ap.add_argument("--collapse-only", default="", help="load this saved model or checkpoint, run only the collapse check")
    ap.add_argument("--min-acc", type=float, default=0.99, help="only for timing on an untrained corpus")
    a = ap.parse_args()
    global MIN_ACC
    MIN_ACC = a.min_acc
    if a.supply_weight < 0:
        ap.error("supply weight must be nonnegative")
    if a.supply_weight and a.method not in ("obs-jepa", "obsw-jepa", "io-jepa"):
        ap.error("supply ablation is supported on v2 JEPA methods only")
    torch.set_num_threads(a.threads)
    torch.set_flush_denormal(True)
    torch.manual_seed(a.seed)
    log = lambda s: print(f"[{a.method} s{a.seed} n{a.n_train}] {s}", flush=True)
    if a.world == "toy45":
        from .splits import composition_split, toy_programs
        pool = NetPool("runs/computejepa/toy_bank.pt")
        pool.acc = [None, None, None]
        names = [p.name for p in pool.programs]
        split = composition_split(toy_programs(), 6, 0)
        tr = [names.index(n) for n in split["train"]]
        te = [names.index(n) for n in split["test"]]
    else:
        pool = NetPool(f"{a.corpus_dir}/corpus_bank.pt")
        blob = torch.load(f"{a.corpus_dir}/corpus_bank.pt")
        pool.acc = [b["acc"] for b in blob["banks"]]
        sp = json.load(open(f"{a.corpus_dir}/corpus_split.json"))
        n_test = len(sp["test"])
        te = list(range(n_test))
        tr = list(range(n_test, n_test + a.n_train))
    train_nets = nets_for(pool, tr, (0, 1))
    new_impl = nets_for(pool, tr, (2,))
    heldout = nets_for(pool, te, (0, 1, 2))
    enc, obj = (a.method.split("-") + [""])[:2]
    need_w = enc == "obsw"
    t0 = time.time()
    res = dict(method=a.method, seed=a.seed, world=a.world, n_train=len(tr),
               n_train_nets=len(train_nets), n_heldout_nets=len(heldout))
    if a.method == "scratch":
        res["heldout"] = scratch_baseline(pool, heldout, [1, 2, 4, 8, 16, 32], 64, seed=a.seed)
    else:
        if a.method == "stat-jepa":  # first-round JEPA, frozen config
            m = v1.train_method("jepa", pool, train_nets, a.frozen_steps, 32, 4, log, seed=a.seed)
            dec = v1.train_decoder(m, pool, train_nets, a.frozen_dec_steps, 32, 4, log, seed=a.seed + 1)
            res["heldout"] = v1.evaluate(m, dec, pool, heldout, [1, 2, 4, 8, 16, 32], 64)
            res["seen_new_seed"] = v1.evaluate(m, dec, pool, new_impl, [1, 4, 16, 32], 64)
            # input-only check on the first-round target
            m2 = Method2("stat", "jepa"); m2.enc.e = m.enc; m2.target = m.target; m2.target_latent = lambda b, m=m: _v1_target(m, b)
            m2.pred = m.pred
            m2.code = lambda b, m=m: m.enc(b["cx"], b["ca"])
            res["input_only"] = input_only_check(m2, pool, train_nets, a.Q, False, log)
            res["collapse"] = _collapse_v1(m, pool, train_nets, heldout)
        else:
            m = Method2(enc, obj, a.supply_weight, a.supply_mode).to(DEVICE)
            res.update(supply_weight=a.supply_weight, supply_mode=a.supply_mode)
            if a.collapse_only:
                st = torch.load(a.collapse_only, map_location=DEVICE, weights_only=False)
                m.load_state_dict(st.get("model", st) if isinstance(st, dict) and "model" in st else st)
                res["collapse"] = _collapse_v2(m, pool, train_nets, heldout, need_w, obj)
                res["collapse_from"] = a.collapse_only
                log(json.dumps(res["collapse"]))
                json.dump(res, open(a.out, "w"), indent=1)
                return
            res["n_params"] = sum(p.numel() for n_, p in m.named_parameters() if not n_.startswith("target"))
            if a.time_only:
                sps = train(m, pool, train_nets, a.steps, a.bs, a.Q, log, a.seed, need_w, time_only=a.time_only)
                json.dump(dict(method=a.method, sec_per_step=sps, n_params=res["n_params"]), open(a.out, "w"))
                log(f"{sps:.3f} s/step, {res['n_params']} parameters")
                return
            if obj == "jepa":
                probe = episode(pool, train_nets[:min(64, len(train_nets))], 16, 4,
                                torch.Generator().manual_seed(712), need_w)
                res["geometry_initial"] = m.geometry(probe)
            train(m, pool, train_nets, a.steps, a.bs, a.Q, log, a.seed, need_w,
                  ckpt=a.out + ".ckpt", ckpt_every=a.ckpt_every)
            if obj == "jepa":
                res["geometry_final"] = m.geometry(probe)
            torch.save(m.state_dict(), a.out + ".model.pt")
            dec = train_decoder(m, pool, train_nets, a.dec_steps, a.bs, a.Q, log, a.seed, need_w)
            res["heldout"] = evaluate(m, dec, pool, heldout, [1, 2, 4, 8, 16, 32], 64, need_w)
            res["seen_new_seed"] = evaluate(m, dec, pool, new_impl, [1, 4, 16, 32], 64, need_w)
            res["swap_heldout_K16"] = swap(m, dec, pool, heldout, 16, 64, need_w)
            if obj == "jepa":
                res["input_only"] = input_only_check(m, pool, train_nets, a.Q, need_w, log)
            res["collapse"] = _collapse_v2(m, pool, train_nets, heldout, need_w, obj)
    res["seconds"] = round(time.time() - t0)
    log(json.dumps(res))
    json.dump(res, open(a.out, "w"), indent=1)


def _collapse_v2(m, pool, train_nets, heldout, need_w, obj):
    from .collapse import collapse_stats, find_final_ln
    m.eval()
    tfn = m.target_raw if obj == "jepa" else None
    ln = find_final_ln(m.enc)
    return dict(train=collapse_stats(m.code, ln, episode, pool, train_nets, need_w=need_w, target_pre_fn=tfn),
                heldout=collapse_stats(m.code, ln, episode, pool, heldout, need_w=need_w, target_pre_fn=tfn))


def _collapse_v1(m, pool, train_nets, heldout):
    from .collapse import collapse_stats

    def tfn(b):
        n, Q, _ = b["qx"].shape
        return m.target(b["qx"].reshape(n * Q, 1, L), b["qa"].reshape(n * Q, 1, -1)).mean(1).view(n, Q, D)
    code = lambda b: m.enc(b["cx"], b["ca"])
    return dict(train=collapse_stats(code, m.enc.ln, episode, pool, train_nets, target_pre_fn=tfn),
                heldout=collapse_stats(code, m.enc.ln, episode, pool, heldout, target_pre_fn=tfn))


def _v1_target(m, b):
    n, Q, _ = b["qx"].shape
    with torch.no_grad():
        t = m.target(b["qx"].reshape(n * Q, 1, L), b["qa"].reshape(n * Q, 1, -1)).mean(1).view(n, Q, D)
    return F.layer_norm(t, (D,))


if __name__ == "__main__":
    main()
