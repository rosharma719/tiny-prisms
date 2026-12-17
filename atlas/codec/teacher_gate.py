"""Strict horizon-specific qualification on fresh CLRS/census graphs.

Run in native JAX environment, e.g.
PYTHONPATH=runs/census/tfstub:runs/census/src/cold-attention:. runs/census/jax-env/bin/python -m atlas.codec.teacher_gate --out runs/codec/teacher-gate-fresh.json
This is a new audit, not training. Fixed horizons are declared before evaluation.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from atlas.codec.teacher_sizes import exact, TRAJ, ZOO

def stable_gate(per_loop, horizon, window=3):
    if horizon < window or len(per_loop) < horizon:
        return False
    return all(float(x["exact"]) == 1.0 for x in per_loop[horizon-window:horizon])

def main():
    from witness_clrs import generate as G
    from witness_clrs import weights as W
    from witness_clrs.evaluate import predict_loops
    from witness_clrs.scoring import score
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seed",type=int,default=1709002)
    p.add_argument("--graphs",type=int,default=128)
    p.add_argument("--sizes",type=int,nargs="+",default=[16,32,64])
    p.add_argument("--horizons",type=int,nargs="+",default=[8,16])
    a=p.parse_args()
    assert min(a.horizons)>=3 and a.graphs>0
    assert all(a.seed+n not in (910002,910003,910064) for n in a.sizes)
    index=json.loads((TRAJ/"index.json").read_text())
    out={"config":vars(a).copy(),"teachers":{}}
    out["config"]["out"]=str(a.out)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    for e in index:
        weights,cfg=W.load(ZOO/e["name"])
        outs=[tuple(o) for o in e["outputs"]]
        row={}
        for n in a.sizes:
            d=G.pack(G.sample(e["task"],a.graphs,n,a.seed+n),n)
            pl=predict_loops(weights,cfg,outs,d,loops=max(a.horizons))
            per=[]
            for l in range(max(a.horizons)):
                pred={name:pl[name][l] for name,_ in outs}
                ok=exact(pred,d,outs,n)
                per.append({"score":float(score(pred,d,outs)),"exact":float(ok.mean()),"wrong_cases":int((~ok).sum())})
            row[str(n)]={"per_loop":per,"gates":{str(h):stable_gate(per,h) for h in a.horizons},"graph_loops":a.graphs*max(a.horizons)}
        out["teachers"][e["name"]]=row
        a.out.write_text(json.dumps(out,indent=2))
        print(e["name"],{n:r["gates"] for n,r in row.items()},flush=True)
if __name__=="__main__":
    main()
