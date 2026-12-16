"""Time an InterpBench-sized transformer trained from scratch on CPU.

Sizes follow InterpBench's published metadata (case 63, "count of elements less
than each element": 2 layers, d_model 24, 4 heads of width 6, d_mlp 96, context
10 with BOS, 10 input values, 10 output classes; and case 21, the largest
non-IOI Tracr case seen: 4 layers, d_model 50, 4 heads of width 12).

Two costs are measured:
  * behaviour-only training to 100% validation accuracy (Adam, lr 1e-3,
    batch 512, as in InterpBench), which is a lower bound on time;
  * the cost of one SIIT-style step: behaviour loss + an interchange loss that
    patches a random head's output from a source batch + a strictness loss that
    patches a random other head. Without the case's circuit map this is a cost
    estimate, not real SIIT.
"""
from __future__ import annotations

import argparse
import json
import time

import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
    def __init__(self, d_model, n_heads, d_head, d_mlp):
        super().__init__()
        self.n_heads, self.d_head = n_heads, d_head
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * n_heads * d_head)
        self.o = nn.Linear(n_heads * d_head, d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(nn.Linear(d_model, d_mlp), nn.ReLU(), nn.Linear(d_mlp, d_model))

    def forward(self, x, patch=None):
        b, t, _ = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(b, t, 3, self.n_heads, self.d_head).unbind(2)
        att = torch.einsum("bqhd,bkhd->bhqk", q, k) / self.d_head**0.5
        z = torch.einsum("bhqk,bkhd->bqhd", att.softmax(-1), v)  # per-head outputs
        if patch is not None:
            head, src = patch
            z = z.clone()
            z[:, :, head] = src
        self.last_z = z
        x = x + self.o(z.reshape(b, t, -1))
        return x + self.mlp(self.ln2(x))


class TinyTransformer(nn.Module):
    def __init__(self, n_layers, d_model, n_heads, d_head, d_mlp, n_ctx, d_vocab, d_out):
        super().__init__()
        self.emb = nn.Embedding(d_vocab, d_model)
        self.pos = nn.Parameter(torch.randn(n_ctx, d_model) * 0.02)
        self.blocks = nn.ModuleList(Block(d_model, n_heads, d_head, d_mlp) for _ in range(n_layers))
        self.unembed = nn.Linear(d_model, d_out)

    def forward(self, tokens, patches=None):
        x = self.emb(tokens) + self.pos[: tokens.shape[1]]
        for i, blk in enumerate(self.blocks):
            x = blk(x, None if patches is None else patches.get(i))
        return self.unembed(x)


def make_batch(n, n_ctx, n_vals, gen):
    """Task of InterpBench case 63: for each position, count earlier-or-later
    elements smaller than it (whole sequence, bidirectional). Token 0 is BOS."""
    xs = torch.randint(0, n_vals, (n, n_ctx - 1), generator=gen)
    y = (xs.unsqueeze(1) < xs.unsqueeze(2)).sum(-1)  # counts in 0..n_ctx-2
    tokens = torch.cat([torch.full((n, 1), n_vals), xs + 0], 1)  # BOS id = n_vals
    return tokens, y


def run(cfg, max_steps, siit_steps, seed=0):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = TinyTransformer(**cfg)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    vx, vy = make_batch(4096, cfg["n_ctx"], cfg["d_vocab"] - 1, gen)
    t0 = time.perf_counter()
    reached = None
    for step in range(1, max_steps + 1):
        x, y = make_batch(512, cfg["n_ctx"], cfg["d_vocab"] - 1, gen)
        loss = F.cross_entropy(model(x)[:, 1:].reshape(-1, cfg["d_out"]), y.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 100 == 0:
            with torch.no_grad():
                acc = (model(vx)[:, 1:].argmax(-1) == vy).all(-1).float().mean().item()
            if acc == 1.0:
                reached = step
                break
    behaviour_s = time.perf_counter() - t0

    # SIIT-style step cost
    nl, nh = cfg["n_layers"], cfg["n_heads"]
    t1 = time.perf_counter()
    for _ in range(siit_steps):
        base, yb = make_batch(512, cfg["n_ctx"], cfg["d_vocab"] - 1, gen)
        src, ys = make_batch(512, cfg["n_ctx"], cfg["d_vocab"] - 1, gen)
        lb = F.cross_entropy(model(base)[:, 1:].reshape(-1, cfg["d_out"]), yb.reshape(-1))
        layer, head, other = torch.randint(nl, ()).item(), torch.randint(nh, ()).item(), torch.randint(nh, ()).item()
        with torch.no_grad():
            model(src)
            src_z = model.blocks[layer].last_z[:, :, head].clone()
        out = model(base, patches={layer: (head, src_z)})
        liit = F.cross_entropy(out[:, 1:].reshape(-1, cfg["d_out"]), ys.reshape(-1))  # stand-in target
        out2 = model(base, patches={layer: (other, src_z)})
        lsiit = F.cross_entropy(out2[:, 1:].reshape(-1, cfg["d_out"]), yb.reshape(-1))
        opt.zero_grad(); (lb + liit + lsiit).backward(); opt.step()
    siit_step_s = (time.perf_counter() - t1) / siit_steps
    return dict(cfg=cfg, n_params=n_params, steps_to_100pct=reached, steps_run=step,
                behaviour_seconds=round(behaviour_s, 1),
                behaviour_step_ms=round(1000 * behaviour_s / step, 2),
                siit_step_ms=round(1000 * siit_step_s, 2),
                threads=torch.get_num_threads())


SIZES = {
    "case63_like": dict(n_layers=2, d_model=24, n_heads=4, d_head=6, d_mlp=96, n_ctx=10, d_vocab=11, d_out=10),
    "case21_like": dict(n_layers=4, d_model=50, n_heads=4, d_head=12, d_mlp=200, n_ctx=10, d_vocab=11, d_out=10),
}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-steps", type=int, default=20000)
    ap.add_argument("--siit-steps", type=int, default=200)
    ap.add_argument("--out", default="runs/computejepa/cpu_timing.json")
    a = ap.parse_args()
    results = {}
    for name, cfg in SIZES.items():
        results[name] = run(cfg, a.max_steps, a.siit_steps)
        print(name, json.dumps(results[name]), flush=True)
    with open(a.out, "w") as f:
        json.dump(results, f, indent=2)
