"""Warm-start failing native census checkpoints on ground truth, not teacher imitation.

Run in pinned witness_clrs JAX environment on GPU. No dependency on torch port.
python -m atlas.codec.repair_teachers --name census/dfs/seed0 --out runs/census/repaired
Outputs independent checkpoints; never overwrites the original zoo.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
from atlas.codec.teacher_sizes import ZOO,exact

def main():
    import jax
    import jax.numpy as jnp
    import optax
    from witness_clrs import generate as G, weights as W, evaluate as E
    from witness_clrs.data import model_inputs,targets
    from witness_clrs.model import loss_fn
    from witness_clrs.tasks import OUTPUTS
    from witness_clrs.train import decay_mask
    ap=argparse.ArgumentParser()
    ap.add_argument("--name",required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--zoo",type=Path,default=ZOO)
    ap.add_argument("--updates",type=int,default=6000)
    ap.add_argument("--pool",type=int,default=512)
    ap.add_argument("--batch",type=int,default=4)
    ap.add_argument("--lr",type=float,default=1e-4)
    ap.add_argument("--seed",type=int,default=1801000)
    a=ap.parse_args()
    if a.updates<3 or a.pool<a.batch or a.batch<1: raise ValueError("bad budget")
    task=a.name.split("/")[1]
    p,cfg=W.load(a.zoo/a.name);mc=cfg["model"];outs=OUTPUTS[task]
    assert mc["block"]=="census"
    dest=a.out/a.name
    if dest.exists(): raise FileExistsError(dest)
    dest.mkdir(parents=True)
    rng=np.random.default_rng(a.seed)
    sizes=(16,32,64); horizons=(8,12,16)
    # Distinct fixed seed namespaces; fresh audit is never used for model selection.
    training={n:G.pack(G.sample(task,a.pool,n,a.seed+n),n) for n in sizes}
    valid={n:G.pack(G.sample(task,32,n,a.seed+10000+n),n) for n in sizes}
    audit={n:G.pack(G.sample(task,128,n,a.seed+20000+n),n) for n in sizes}
    tx=optax.chain(optax.clip_by_global_norm(1.),optax.adamw(a.lr,weight_decay=0.01,mask=decay_mask(p)))
    state=tx.init(p)
    def build(K):
        @jax.jit
        def step(p,s,x,y):
            loss,grad=jax.value_and_grad(loss_fn)(p,mc,x,y,K,outs)
            u,s=tx.update(grad,s,p)
            return optax.apply_updates(p,u),s,loss
        return step
    steps={K:build(K) for K in horizons}
    cost={"train_graph_loops":0,"train_graph_forwards":0,"optimizer_updates":0,"validation_graph_loops":0,"audit_graph_loops":0}
    def evaluate(q,split,kind):
        res={}
        for n,d in split.items():
            pl=E.predict_loops(q,mc,outs,d,16,max(1,min(a.batch,128//n)))
            per=[float(exact({name:pl[name][l] for name,_ in outs},d,outs,n).mean()) for l in range(16)]
            res[str(n)]={"exact":per,"gate8":all(x==1 for x in per[5:8]),"gate16":all(x==1 for x in per[13:16])}
            cost[kind+"_graph_loops"]+=16*len(d["n"])
        return res
    def rank(r):
        # Prioritize the minimum stable exact score across sizes, then mean.
        vals=[x for v in r.values() for x in v["exact"][13:16]]
        return min(vals),sum(vals)/len(vals)
    begin=time.time();base=evaluate(p,valid,"validation")
    best=p;best_rank=rank(base);best_step=0
    W.save(dest/"best",best,cfg)
    with (dest/"progress.jsonl").open("w") as log:
        log.write(json.dumps({"step":0,"validation":base,"cost":cost})+"\n");log.flush()
        for i in range(1,a.updates+1):
            stage=min(2,3*(i-1)//a.updates)
            n=int(rng.choice(sizes[:stage+1]));K=int(rng.choice(horizons[:stage+1]))
            # Mix earlier sizes/horizons, no teacher predictions as targets.
            d=training[n];idx=rng.integers(len(d["n"]),size=a.batch)
            x={k:jnp.asarray(v) for k,v in model_inputs(mc,d,idx,rng).items()}
            y={k:jnp.asarray(v) for k,v in targets(d,idx,outs).items()}
            p,state,loss=steps[K](p,state,x,y)
            loss=float(loss)
            cost["train_graph_loops"]+=a.batch*K;cost["train_graph_forwards"]+=a.batch;cost["optimizer_updates"]+=1
            if not np.isfinite(loss):break
            if i%250==0 or i==a.updates:
                v=evaluate(p,valid,"validation")
                W.save(dest/"latest",p,cfg)
                if rank(v)>best_rank:
                    best,best_rank,best_step=p,rank(v),i
                    W.save(dest/"best",best,cfg)
                row={"step":i,"loss":loss,"validation":v,"best_step":best_step,"cost":cost,"seconds":time.time()-begin}
                log.write(json.dumps(row)+"\n");log.flush()
                print(a.name,i,best_rank,flush=True)
    # Only now use audit data for baseline and selected checkpoint comparison.
    original,_=W.load(a.zoo/a.name)
    report={"config":{k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},"best_step":best_step,
            "baseline_audit":evaluate(original,audit,"audit"),"repaired_audit":evaluate(best,audit,"audit"),
            "cost":cost,"seconds":time.time()-begin}
    (dest/"audit.json").write_text(json.dumps(report,indent=2))
if __name__=="__main__":
    main()
