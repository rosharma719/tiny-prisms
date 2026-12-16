"""Teacher-free Mealy machine extraction from behavioral traces vs GRU activations.
No true state labels, operation names, or candidate functions used by extractors.
"""
import itertools,json,time,random,argparse
from pathlib import Path
import numpy as np
import torch as t
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from teachers import Teacher,gold,TASKS,ROOT

class Machine:
    def __init__(self,trans,out,start=0):self.trans=np.asarray(trans,dtype=int);self.out=np.asarray(out,dtype=int);self.start=int(start)
    def run(self,x,start=None):
        x=np.asarray(x,dtype=int);s=np.full(len(x),self.start,dtype=int) if start is None else np.asarray(start).copy();ys=[];ss=[]
        for b in x.T:ys.append(self.out[s,b]);s=self.trans[s,b];ss.append(s.copy())
        return np.stack(ys,1),np.stack(ss,1)
    def dump(self):return dict(transition=self.trans.tolist(),output=self.out.tolist(),start=self.start)

class Budget(Exception):pass
class Oracle:
    def __init__(self,m,limit):self.m=m;self.limit=limit;self.cache={};self.hidden={};self.steps=0
    @t.no_grad()
    def ask(self,p):
        p=tuple(p)
        if not p:return ()
        if p not in self.cache:
            if len(self.cache)>=self.limit:raise Budget
            l,h=self.m(t.tensor([p]));self.cache[p]=tuple(l[0].argmax(-1).tolist());self.hidden[p]=h[0].numpy();self.steps+=len(p)
        return self.cache[p]

def active(o,seed):
    """L*-style observation table for Mealy machines; bounded random equivalence queries."""
    S=[()];E=[(0,),(1,)];last=None;rg=random.Random(seed);nchecks=0
    def row(s):return tuple(o.ask(s+e)[len(s):] for e in E)
    try:
      while True:
        rs=[row(s) for s in S];changed=False
        for s in S:
            for a in (0,1):
                q=s+(a,)
                if row(q) not in rs:S.append(q);changed=True;break
            if changed:break
        if changed:continue
        for i,s in enumerate(S):
            for j in range(i):
                if rs[i]!=rs[j]:continue
                for a in (0,1):
                    u,v=row(s+(a,)),row(S[j]+(a,))
                    if u!=v:
                        k=next(k for k,(x,y) in enumerate(zip(u,v)) if x!=y);E.append((a,)+E[k]);changed=True;break
                if changed:break
            if changed:break
        if changed:continue
        keys=list(dict.fromkeys(rs));rep=[S[rs.index(k)] for k in keys];tr=[];out=[]
        for s in rep:
            tr.append([keys.index(row(s+(a,))) for a in (0,1)]);out.append([o.ask(s+(a,))[-1] for a in (0,1)])
        last=Machine(tr,out,keys.index(row(())))
        # All counterexample queries are charged. No evaluation cases enter here.
        p=tuple(rg.randrange(2) for _ in range(rg.choice((8,12,16,24))));y=o.ask(p);nchecks+=1
        if tuple(last.run([p])[0][0])!=y:
            for i in range(1,len(p)+1):
                if p[:i] not in S:S.append(p[:i])
            nchecks=0
        if nchecks>=24:break
    except Budget:pass
    return last

def rpni(data):
    """Passive red-blue Mealy state merging; consistent outputs, no task grammar."""
    edges={};prefix={():0};n=1
    for p,y in data.items():
        for i,b in enumerate(p):
            a=p[:i];c=p[:i+1]
            if c not in prefix:prefix[c]=n;n+=1
            k=(prefix[a],b);v=(prefix[c],y[i]);
            if k in edges and edges[k]!=v:raise ValueError('inconsistent teacher prefix')
            edges[k]=v
    def merge(edges,red,u,v):
        par={}
        def root(i):
            while i in par:i=par[i]
            return i
        todo=[(u,v)]
        while todo:
            a,b=map(root,todo.pop())
            if a==b:continue
            if a in red and b in red:return None
            if b in red:a,b=b,a
            par[b]=a;seen={}
            for (s,x),(q,y) in edges.items():
                k=(root(s),x);v=(root(q),y)
                if k in seen:
                    r,z=seen[k]
                    if z!=y:return None
                    if r!=v[0]:todo.append((r,v[0]))
                else:seen[k]=v
        return {(root(s),b):(root(q),y) for (s,b),(q,y) in edges.items()}
    red={0}
    while True:
        blue=sorted({q for (s,b),(q,y) in edges.items() if s in red and q not in red})
        if not blue:break
        b=blue[0]
        for r in sorted(red):
            e=merge(edges,red,r,b)
            if e is not None:edges=e;break
        else:red.add(b)
    keys=sorted({0}|{s for s,b in edges}|{q for q,y in edges.values()});idx={s:i for i,s in enumerate(keys)};tr=[];out=[]
    default=int(sum(y for q,y in edges.values())>len(edges)/2)
    for s in keys:
        tr.append([idx[edges.get((s,b),(s,default))[0]] for b in (0,1)]);out.append([edges.get((s,b),(s,default))[1] for b in (0,1)])
    return Machine(tr,out,idx[0])

def cluster(o,seed):
    """MIPS-inspired continuous-to-discrete extraction; not original integer AE."""
    keys=list(o.cache);rng=np.random.default_rng(seed);rng.shuffle(keys);split=max(1,int(.75*len(keys)));tr=keys[:split];va=keys[split:] or keys[:1];width=o.m.width
    def points(keys):return np.concatenate([np.zeros((1,width),np.float32)]+[o.hidden[p] for p in keys])
    def make(k,keys):
        h=points(keys);km=KMeans(k,n_init=3,random_state=seed).fit(h);starts=km.predict(np.zeros((1,width),np.float32))[0];counts=np.zeros((k,2,k,2),dtype=int)
        for p in keys:
            z=km.predict(o.hidden[p]);prev=np.r_[starts,z[:-1]];np.add.at(counts,(prev,np.array(p),z,np.array(o.cache[p])),1)
        c=counts.reshape(k,2,k*2).argmax(-1);tt=c//2;yy=c%2
        for s,b in zip(*np.where(counts.sum((2,3))==0)):tt[s,b]=s
        return Machine(tt,yy,starts)
    scores=[]
    for k in range(1,min(24,len(points(tr)))+1):
        m=make(k,tr);hits=total=0
        for p in va:
            pred=m.run([p])[0][0];hits+=(pred==o.cache[p]).sum();total+=len(p)
        scores.append((hits/total,k))
    best=max(s for s,k in scores);k=min(k for s,k in scores if s>=best-.005)
    return make(k,keys),dict(chosen_k=k,validation=best)

def random_panel(m,budget,seed):
    o=Oracle(m,budget);r=random.Random(seed)
    while len(o.cache)<budget:o.ask(tuple(r.randrange(2) for _ in range(r.choice((6,10,16,20)))))
    return o

@t.no_grad()
def evaluation(machine,m,task,seed):
    if machine is None:return dict(status='budget exhausted before first closed table')
    g=t.Generator().manual_seed(seed);rows={}
    for length in (10,50,100):
        x=t.randint(2,(512,length),generator=g);p,s=machine.run(x.numpy());native=m(x)[0].argmax(-1).numpy();y=gold(x,task).numpy();rows[str(length)]=dict(teacher_exact=float((p==native).all(1).mean()),gold_exact=float((p==y).all(1).mean()),teacher_token=float((p==native).mean()))
    # Natural full-state interchange: donor prefix then shared suffix. Both arms can replay
    # the donor prefix; this is a causal-interface sanity test, not unique mechanistic evidence.
    a=t.randint(2,(512,12),generator=g);b=t.randint(2,(512,12),generator=g);suffix=t.randint(2,(512,12),generator=g)
    ha=m(a)[1][:,-1];hb=m(b)[1][:,-1];ya=m(suffix,ha[None])[0].argmax(-1).numpy();yb=m(suffix,hb[None])[0].argmax(-1).numpy();sa=machine.run(a.numpy())[1][:,-1];sb=machine.run(b.numpy())[1][:,-1];pred=machine.run(suffix.numpy(),sb)[0];clean=machine.run(suffix.numpy(),sa)[0];changed=ya!=yb;active=changed.any(1)
    causal=dict(exact=float((pred==yb).all(1).mean()),active_cases=int(active.sum()),active_exact=float((pred[active]==yb[active]).all(1).mean()) if active.any() else None,changed_token=float((pred[changed]==yb[changed]).mean()) if changed.any() else None,unchanged_token=float((pred[~changed]==yb[~changed]).mean()),clean_exact=float((clean==ya).all(1).mean()))
    # Ground-truth abstract states are used ONLY for evaluation. Two fit/test batches.
    def labels(x):
        if task=='alternating3':return (2*Fpad(x)[:,:-1]+x).numpy()
        d=int(task[3:]);r=t.zeros(len(x),dtype=t.long);rs=[]
        for c in x.T:r=(2*r+c)%d;rs.append(r)
        return t.stack(rs,1).numpy()
    x=t.randint(2,(256,24),generator=g);q=t.randint(2,(256,24),generator=g);s=machine.run(x.numpy())[1];ss=machine.run(q.numpy())[1];l=labels(x);ll=labels(q);lookup={int(k):int(np.bincount(l[s==k]).argmax()) for k in np.unique(s)};pred=np.vectorize(lambda v:lookup.get(v,-1))(ss)
    return dict(status='ok',states=len(machine.trans),lengths=rows,causal=causal,representation=dict(ari=float(adjusted_rand_score(ll.flatten(),ss.flatten())),probe=float((pred==ll).mean())),machine=machine.dump())
def Fpad(x):return t.nn.functional.pad(x,(1,0))

def main():
    p=argparse.ArgumentParser();p.add_argument('--budgets',nargs='+',type=int,default=[8,16,32,64,128]);p.add_argument('--tasks',nargs='+',default=TASKS);p.add_argument('--seeds',nargs='+',type=int,default=[0,1,2]);a=p.parse_args();t.set_num_threads(1);rows=[]
    qualification=json.loads((ROOT/'teachers.json').read_text())
    for rec in qualification:
      task,seed=rec['task'],rec['seed']
      if task not in a.tasks or seed not in a.seeds:continue
      if rec['qual20']['exact']<.98 or rec['qual50']['exact']<.95:print('SKIP',task,seed,flush=True);continue
      m=Teacher();m.load_state_dict(t.load(ROOT/f'{task}-{seed}.pt',weights_only=True));m.eval()
      for budget in a.budgets:
        start=time.perf_counter();oa=Oracle(m,budget);am=active(oa,902);orr=random_panel(m,budget,902);arms=[('active_behavior',am,oa,{}),('passive_behavior',rpni(orr.cache),orr,{})]
        for name,o in [('active_hidden',oa),('passive_hidden',orr)]:
            try:mod,meta=cluster(o,seed);arms.append((name,mod,o,meta))
            except Exception as e:arms.append((name,None,o,{'error':repr(e)}))
        for arm,mod,o,meta in arms:
            r=dict(task=task,seed=seed,budget=budget,arm=arm,queries=len(o.cache),teacher_steps=o.steps,**meta,**evaluation(mod,m,task,1042));rows.append(r)
        (ROOT/'extraction.json').write_text(json.dumps(rows,indent=2));print(task,seed,budget,[(r['arm'],r.get('states'),round(r.get('lengths',{}).get('50',{}).get('gold_exact',0),3)) for r in rows[-4:]],round(time.perf_counter()-start,2),flush=True)
if __name__=='__main__':main()
