"""Mealy observation-table active behavioral baseline; no ground truth for fitting.
Discover candidate input/output independence by matched input edits; verify only on evaluation.
Exact equivalence oracle unavailable: random teacher queries for counterexamples, charged.
"""
import torch as t,numpy as np,json,time,itertools
from product import Product,data,ROOT
from product_extract import verify,ref,joint_ref,run

class Oracle:
    def __init__(self,m,head=None,channel=None):self.m=m;self.head=head;self.channel=channel;self.cache={};self.calls=0;self.steps=0
    @t.no_grad()
    def __call__(self,w):
        w=tuple(w)
        if not w:return ()
        if w not in self.cache:
            if self.channel is None:x=t.tensor([(a//2,a%2) for a in w])[None]
            else:
                x=t.zeros((1,len(w),2),dtype=t.long);x[0,:,self.channel]=t.tensor(w)
            y=(self.m(x)[0][0]>0).long().numpy();out=tuple((int(a),int(b)) for a,b in y) if self.head is None else tuple((int(a),) for a in y[:,self.head]);self.cache[w]=out;self.calls+=1;self.steps+=len(w)
        return self.cache[w]

def learn(oracle,A,seed,maxrounds=20):
    rng=np.random.default_rng(seed);S=[()];E=[(a,) for a in range(A)];rounds=[]
    def row(s):return tuple(oracle(s+e)[len(s):] for e in E)
    for epoch in range(maxrounds):
        for step in range(100):
            rows={s:row(s) for s in S};values=set(rows.values());bad=next((s+(a,) for s in S for a in range(A) if row(s+(a,)) not in values),None)
            if bad is not None:S.append(bad);continue
            change=None
            for i,s in enumerate(S):
                for u in S[:i]:
                    if rows[s]!=rows[u]:continue
                    for a in range(A):
                        rs,ru=row(s+(a,)),row(u+(a,))
                        if rs!=ru:change=(a,)+E[next(j for j,(x,y) in enumerate(zip(rs,ru)) if x!=y)];break
                    if change is not None:break
                if change is not None:break
            if change is not None:E.append(change);continue
            break
        else:raise RuntimeError('closure timeout')
        rep={}
        for s in S:rep.setdefault(row(s),s)
        keys=list(rep);idx={r:i for i,r in enumerate(keys)};tr=[];out=[]
        for r,s in rep.items():
            tr.append([idx[row(s+(a,))] for a in range(A)]);out.append([oracle(s+(a,))[-1] for a in range(A)])
        M=(np.array(tr),np.array(out),idx[row(())]);counter=None
        # Random equivalence approximation, not a gold oracle. 32 fixed-length teacher words per round.
        tests=rng.integers(A,size=(32,24));pred,_=run(M,tests)
        for w,p in zip(tests,pred):
            actual=np.array(oracle(tuple(w.tolist())))
            if not np.array_equal(actual,p):counter=tuple(w.tolist());break
        rounds.append(dict(states=len(tr),calls=oracle.calls,steps=oracle.steps,counterexample=counter is not None))
        if counter is None:return M,rounds
        for n in range(1,len(counter)+1):
            if counter[:n] not in S:S.append(counter[:n])
    return M,rounds

@t.no_grad()
def dependency(m,seed):
    g=t.Generator().manual_seed(seed);x=t.randint(2,(32,12,2),generator=g);base=m(x)[0]>0;result=[]
    for j in (0,1):
        v=x.clone();v[:,:,j]=1-v[:,:,j];delta=(m(v)[0]>0)!=base;result.append(delta.float().mean((0,1)).tolist())
    # assume separable ONLY if each output changes for precisely one channel, and permutation is bijective.
    a=np.array(result);deps=[np.flatnonzero(a[:,h]>0).tolist() for h in (0,1)];return result,[v[0] for v in deps] if all(len(v)==1 for v in deps) and deps[0]!=deps[1] else None

def main():
    t.set_num_threads(1);rows=[];start=time.perf_counter()
    for seed in range(3):
        m=Product();m.load_state_dict(t.load(ROOT/f'product-{seed}.pt',weights_only=True));m.eval()
        effects,dep=dependency(m,5600);assert dep is not None
        for arm in ('joint','discovered_factorization'):
            calls=steps=0;cert=[];machines=[];logs=[];ts=time.perf_counter()
            for head in ([None] if arm=='joint' else [0,1]):
                o=Oracle(m,head,None if head is None else dep[head]);machine,log=learn(o,4 if head is None else 2,seed+90);calls+=o.calls;steps+=o.steps;cert.append(verify(machine,joint_ref() if head is None else ref((3,5)[head])));machines.append(dict(tr=machine[0].tolist(),out=machine[1].tolist(),init=machine[2]));logs.append(log)
            discovery_steps=32*12*3 if arm!='joint' else 0
            row=dict(seed=seed,arm=arm,dependency_effects=effects,dependency=dep,calls=calls,steps=steps,dependency_steps=discovery_steps,certificates=cert,machines=machines,rounds=logs,seconds=time.perf_counter()-ts);rows.append(row);print(seed,arm,calls,steps,cert,[len(v['tr']) for v in machines],flush=True)
    (ROOT/'active_quotient.json').write_text(json.dumps(dict(rows=rows,seconds=time.perf_counter()-start),indent=2))
if __name__=='__main__':main()
