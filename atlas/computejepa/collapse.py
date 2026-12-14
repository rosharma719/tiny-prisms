"""Collapse check: does a normalisation at the end of the encoder hide collapse?

Background: arXiv 2611.21596 (SADL) reports that a normalised projector can make
an encoder look healthy while the encoder underneath has nearly collapsed, for
example two values 4.99 and 5.01 that normalise to -1 and 1 just like 1 and 9.
Our encoders end in a LayerNorm (per example, across features) and the JEPA
target is layer-normed too, so we measure the code just BEFORE and just AFTER
that last normalisation.

For a set of networks, each seen twice through independent observation sets:
  eff_rank     effective rank (exp of the entropy of the singular values) of the
               centred codes across networks; high means many directions used
  spread       share of the code's energy that varies across networks
               (total variance across networks / mean squared length); near 0
               means every network gets nearly the same vector
  signal       variance across networks / variance between two looks at the
               same network; near 0 means the code mostly reflects which
               observations happened to be drawn, not which network it is
The same three numbers are given for the JEPA target, across query inputs.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def eff_rank(Z):
    Z = Z - Z.mean(0, keepdim=True)
    s = torch.linalg.svdvals(Z.double())
    p = s / s.sum().clamp_min(1e-12)
    p = p[p > 0]
    return float(torch.exp(-(p * p.log()).sum()))


def spread(Z):
    var = Z.var(0, unbiased=False).sum()
    return float(var / (Z.pow(2).sum(1).mean().clamp_min(1e-12)))


def _stats(Z1, Z2):
    between = ((Z1 + Z2) / 2).var(0, unbiased=False).sum()
    within = ((Z1 - Z2) ** 2).sum(1).mean() / 4  # variance of one look around the pair mean
    return dict(eff_rank=round(eff_rank(Z1), 2), spread=round(spread(Z1), 4),
                signal=round(float(between / within.clamp_min(1e-12)), 3),
                scale=round(float(Z1.pow(2).sum(1).mean().sqrt()), 4))


def find_final_ln(enc):
    """The LayerNorm whose output is the code."""
    mods = dict(enc.named_modules())
    for name in ("block.ln", "e.block.ln", "ln", "e.ln"):
        if name in mods and isinstance(mods[name], torch.nn.LayerNorm):
            return mods[name]
    raise ValueError("no final LayerNorm found")


@torch.no_grad()
def collapse_stats(code_fn, ln, episode, pool, nets, K=16, Q=4, need_w=False, target_pre_fn=None,
                   seed=3, chunk=48):
    """code_fn(batch) -> code; ln: the final LayerNorm module of the encoder;
    target_pre_fn(batch) -> (n, Q, D) target latents before their layer_norm."""
    cap = {}
    h = ln.register_forward_hook(lambda mod, inp, out: cap.update(pre=inp[0].detach(), post=out.detach()))
    looks = []
    tgt = []
    try:
        for look in range(2):
            g = torch.Generator().manual_seed(seed + look)
            pre, post = [], []
            for c0 in range(0, len(nets), chunk):
                b = episode(pool, nets[c0:c0 + chunk], K, Q, g, need_w)
                code_fn(b)
                pre.append(cap["pre"].float().mean(1).cpu())
                post.append(cap["post"].float().mean(1).cpu())
                if target_pre_fn is not None and look == 0:
                    tgt.append(target_pre_fn(b).reshape(-1, cap["post"].shape[-1]).float().cpu())
            looks.append((torch.cat(pre), torch.cat(post)))
    finally:
        h.remove()
    (pre1, post1), (pre2, post2) = looks
    res = dict(n_nets=len(nets), code_before_norm=_stats(pre1, pre2), code_after_norm=_stats(post1, post2))
    if tgt:
        T = torch.cat(tgt)
        Tn = F.layer_norm(T, (T.shape[-1],))
        res["target_before_norm"] = dict(eff_rank=round(eff_rank(T), 2), spread=round(spread(T), 4),
                                         scale=round(float(T.pow(2).sum(1).mean().sqrt()), 4))
        res["target_after_norm"] = dict(eff_rank=round(eff_rank(Tn), 2), spread=round(spread(Tn), 4),
                                        scale=round(float(Tn.pow(2).sum(1).mean().sqrt()), 4))
    return res
