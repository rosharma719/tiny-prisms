"""Bridge objectives between frozen graph operators, tested on withheld operations.

    python -m atlas.stitch.graph_bridge --run runs/graph-prh-full --objectives direct rollout

Both networks of a full-operation pair (graph_prh --full-ops) implement all four operations,
so any operation can follow any handoff. Networks are frozen; only the bridge is trained.

Bridges (identical capacity: one node-wise affine map per direction; identical base graphs,
initialization, optimizer and number of updates for every learned variant):
  B0r      closed-form ridge on fresh encodings (graph_prh's bridge; reference)
  B0       align on fresh encodings                      ||B(h_s) - h_r||^2
  B0+dec   B0 + receiver decode consistency              CE(dec_r(B(h_s)), x)
  B1       align on transition-produced states           ||B(F_s(..F_s(h_s,o1)..)) - enc_r(gold)||^2
  B2       B0 + commutation                              ||B(F_s(h_s,o)) - F_r(B(h_s),o)||^2
  B2+dec   B2 + decode consistency
  B3       B2 + commutation on interchange-intervened states (a random half of node latents
           replaced by the same nodes' latents for a different input on the same graph).
           A node-wise bridge commutes with node interchange by construction, so B3's extra
           signal is commutation on these off-trajectory states.
Operation-dependent signals (B1 rollouts, B2/B3 commutation) never see the withheld operation;
B0 and B0+dec use no operations at all. Every fold withholds one of the four operations.

Evaluation per fold, direction and operation (fresh 16-node test graphs, plus 64-node):
  commute  normalized commutation error
  handoff  receiver executes o on the bridged state: dec_r(F_r(B(h_s), o)) == o(x)
  readout  sender executes o, bridge, receiver reads: dec_r(B(F_s(h_s, o))) == o(x)
  chains   alternating sender/receiver compositions; 'seen' uses trained ops only, 'withheld'
           puts the withheld op at every post-handoff (odd) step.
Baselines on identical cases: receiver-native (enc_r on gold; ceiling for handoff/readout)
and decode/re-encode.
"""
import argparse
import json
import random
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from atlas.stitch.graph_prh import ALL, Operator, gold, generator, ridge, sample

ARCHS = ("gnn", "attention")
LEARNED = ("B0", "B0+dec", "B1", "B2", "B2+dec", "B3")


def load_pair(run, tag, device):
    nets, settings = [], None
    for arch in ARCHS:
        ck = torch.load(Path(run) / f"{tag}-{arch}.pt", map_location=device, weights_only=True)
        if tuple(ck["ops"]) != ALL:
            raise ValueError(f"{tag}-{arch} is not a full-operation model")
        net = Operator(ck["settings"]["width"], arch).to(device)
        net.load_state_dict(ck["model"])
        nets.append(net.eval().requires_grad_(False))
        settings = ck["settings"]
    return nets, settings


@torch.no_grad()
def native(net, n, degree, device, seed, test):
    g = generator(device, seed)
    x, adj = sample(test, n, degree, device, g)
    out = {}
    for op in ALL:
        eq = net.decode(net.step(net.encode(x, adj), adj, op)).argmax(-1) == gold(x, adj, op)
        out[op] = {"node": eq.float().mean().item(), "exact": eq.all(-1).float().mean().item()}
    return out


def train_bridge(kind, s, r, pool, trained_ops, args, seed):
    """Learned bridge from sender net s to receiver net r on the fixed pool of base graphs."""
    x, adj, x2 = pool
    torch.manual_seed(seed)
    width = s.embed.weight.shape[1]
    bridge = nn.Linear(width, width).to(x.device)
    opt = torch.optim.Adam(bridge.parameters(), args.bridge_lr)
    with torch.no_grad():
        hs, hr = s.encode(x, adj), r.encode(x, adj)
        var = hr.var().clamp_min(1e-6)
        hs_int = None
        if kind == "B3":
            mask = torch.rand(x.shape, device=x.device, generator=generator(x.device, seed + 1)) < 0.5
            hs_int = torch.where(mask[..., None], s.encode(x2, adj), hs)
        trans = []
        if kind == "B1":
            rng = random.Random(seed)
            for depth in (1, 2, 3):
                for _ in range(args.b1_sequences):
                    h, y = hs, x
                    for _ in range(depth):
                        op = rng.choice(trained_ops)
                        h, y = s.step(h, adj, op), gold(y, adj, op)
                    trans.append((h, r.encode(y, adj)))
        sent = {op: s.step(hs, adj, op) for op in trained_ops} if kind.startswith(("B2", "B3")) else {}
        sent_int = {op: s.step(hs_int, adj, op) for op in trained_ops} if kind == "B3" else {}
    for _ in range(args.bridge_steps):
        if kind == "B1":
            loss = sum(F.mse_loss(bridge(h), t) for h, t in trans) / len(trans) / var
        else:
            loss = F.mse_loss(bridge(hs), hr) / var
        if kind.startswith(("B2", "B3")):
            with torch.enable_grad():
                mapped = bridge(hs)
                loss = loss + sum(F.mse_loss(bridge(sent[op]), r.step(mapped, adj, op))
                                  for op in trained_ops) / len(trained_ops) / var
        if kind == "B3":
            mapped = bridge(hs_int)
            loss = loss + sum(F.mse_loss(bridge(sent_int[op]), r.step(mapped, adj, op))
                              for op in trained_ops) / len(trained_ops) / var
        if kind.endswith("+dec"):
            loss = loss + F.cross_entropy(r.decode(bridge(hs)).flatten(0, 1), x.flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    bridge.eval().requires_grad_(False)
    return (lambda h, adj: bridge(h)), loss.item()


@torch.no_grad()
def evaluate(nets, bridges, withheld, args, seed):
    """bridges[name] = (A->B fn, B->A fn); each fn(h, adj)."""
    trained = [o for o in ALL if o != withheld]
    rng = random.Random(seed)
    g = generator(args.device, seed)
    res = {}
    for size in (args.n, 4 * args.n):
        x, adj = sample(args.test, size, args.degree, args.device, g)
        seqs = {"seen": [[rng.choice(trained) for _ in range(args.chain)] for _ in range(args.sequences)],
                "withheld": [[withheld if t % 2 else rng.choice(trained) for t in range(args.chain)]
                             for _ in range(args.sequences)]}
        for name, pair in bridges.items():
            row = {"commute": {}, "handoff": {}, "readout": {}}
            for d, (s, r) in enumerate(((0, 1), (1, 0))):
                f = pair[d]
                hs, hr = nets[s].encode(x, adj), nets[r].encode(x, adj)
                var = hr.var().clamp_min(1e-6)
                for op in ALL:
                    y = gold(x, adj, op)
                    mapped = f(hs, adj)
                    after = nets[r].step(mapped, adj, op)
                    row["commute"][f"{d}:{op}"] = (F.mse_loss(f(nets[s].step(hs, adj, op), adj), after) / var).item()
                    row["handoff"][f"{d}:{op}"] = (nets[r].decode(after).argmax(-1) == y).all(-1).float().mean().item()
                    read = nets[r].decode(f(nets[s].step(hs, adj, op), adj)).argmax(-1)
                    row["readout"][f"{d}:{op}"] = (read == y).all(-1).float().mean().item()
            for cond, cond_seqs in seqs.items():
                for length in sorted({2, 4, args.chain}):
                    acc = 0.0
                    for seq in cond_seqs:
                        h, y = nets[0].encode(x, adj), x
                        for t, op in enumerate(seq[:length]):
                            j = t % 2
                            if t:
                                h = pair[1 - j](h, adj)  # sender 1-j: direction index 0 is A->B
                            h, y = nets[j].step(h, adj, op), gold(y, adj, op)
                        acc += (nets[(length - 1) % 2].decode(h).argmax(-1) == y).all(-1).float().mean().item()
                    row[f"chain{length}_{cond}"] = acc / len(cond_seqs)
            res.setdefault(size, {})[name] = row
    return res


def summarize(res, withheld):
    """Average over directions; split trained vs withheld operation."""
    out = {}
    for size, by_name in res.items():
        for name, row in by_name.items():
            s = {}
            for metric in ("commute", "handoff", "readout"):
                vals = row[metric]
                s[f"{metric}_seen"] = sum(v for k, v in vals.items() if int(k.split(":")[1]) != withheld) / 6
                s[f"{metric}_withheld"] = sum(v for k, v in vals.items() if int(k.split(":")[1]) == withheld) / 2
            s.update({k: v for k, v in row.items() if k.startswith("chain")})
            out.setdefault(size, {})[name] = s
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", default="runs/graph-prh-full")
    p.add_argument("--objectives", nargs="+", default=["direct", "rollout", "jepa"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--pool", type=int, default=64, help="base graphs shared by every bridge")
    p.add_argument("--bridge-steps", type=int, default=2000)
    p.add_argument("--bridge-lr", type=float, default=3e-3)
    p.add_argument("--b1-sequences", type=int, default=4)
    p.add_argument("--test", type=int, default=256)
    p.add_argument("--sequences", type=int, default=8)
    p.add_argument("--chain", type=int, default=8)
    p.add_argument("--qualify", type=float, default=0.95, help="min native node accuracy per op")
    a = p.parse_args()
    torch.set_float32_matmul_precision("high")
    for objective in a.objectives:
        tag = f"full-{objective}-s{a.seed}"
        nets, s = load_pair(a.run, tag, a.device)
        a.n, a.degree = s["n"], s["degree"]
        nat = [native(net, a.n, a.degree, a.device, 5150, a.test) for net in nets]
        qualified = all(v["node"] >= a.qualify for n in nat for v in n.values())
        print(objective, "native", json.dumps(nat), "qualified" if qualified else "NOT QUALIFIED", flush=True)
        report = {"objective": objective, "native": nat, "qualified": qualified, "settings": vars(a), "folds": {}}
        if not qualified:
            Path(a.run, f"bridge-{tag}.json").write_text(json.dumps(report, indent=1))
            continue
        g = generator(a.device, a.seed + 777)
        x, adj = sample(a.pool, a.n, a.degree, a.device, g)
        x2 = torch.randint(0, 8, x.shape, device=a.device, generator=g)
        pool = (x, adj, x2)
        for withheld in ALL:
            trained = [o for o in ALL if o != withheld]
            with torch.no_grad():
                ha, hb = nets[0].encode(x, adj), nets[1].encode(x, adj)
                r_ab, r_ba = ridge(ha, hb), ridge(hb, ha)
            bridges = {"B0r": (lambda h, adj, f=r_ab: f(h), lambda h, adj, f=r_ba: f(h)),
                       "decode": (lambda h, adj: nets[1].encode(nets[0].decode(h).argmax(-1), adj),
                                  lambda h, adj: nets[0].encode(nets[1].decode(h).argmax(-1), adj))}
            losses = {}
            for kind in LEARNED:
                fab, lab = train_bridge(kind, nets[0], nets[1], pool, trained, a, a.seed + 10)
                fba, lba = train_bridge(kind, nets[1], nets[0], pool, trained, a, a.seed + 10)
                bridges[kind], losses[kind] = (fab, fba), (lab, lba)
            res = evaluate(nets, bridges, withheld, a, a.seed + 1000 + withheld)
            report["folds"][withheld] = {"final_losses": losses, "raw": res, "summary": summarize(res, withheld)}
            Path(a.run, f"bridge-{tag}.json").write_text(json.dumps(report, indent=1))
            print(f"\n{objective} withheld op {withheld}  ({a.n} nodes; commute err / handoff / readout / chain8, seen|withheld)",
                  flush=True)
            for name, q in report["folds"][withheld]["summary"][a.n].items():
                print(f"  {name:7s} {q['commute_seen']:.3f}|{q['commute_withheld']:.3f}  "
                      f"{q['handoff_seen']:.2f}|{q['handoff_withheld']:.2f}  "
                      f"{q['readout_seen']:.2f}|{q['readout_withheld']:.2f}  "
                      f"{q[f'chain{a.chain}_seen']:.2f}|{q[f'chain{a.chain}_withheld']:.2f}", flush=True)


if __name__ == "__main__":
    main()
