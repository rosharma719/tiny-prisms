"""Learn a causal-future feature map from observed hidden states and suffix outcomes.
No extra teacher queries or state labels. Fit separate ridge readouts per suffix.
Then cluster predictive signatures and induce a new executable state machine.
"""
import itertools,json,time,argparse
import numpy as np
import torch as t
from sklearn.cluster import KMeans
from extract import Machine,Oracle,active,random_panel,evaluation
from teachers import ROOT,TASKS,Teacher

def future(o,seed,shuffle=False):
    keys=list(o.cache);rng=np.random.default_rng(seed);rng.shuffle(keys);split=max(1,int(.75*len(keys)));tr=keys[:split];va=keys[split:] or keys[:1];w=o.m.width
    states={p:np.concatenate([np.zeros((1,w),np.float32),o.hidden[p]]) for p in keys}
    # A matched control destroys within-trajectory hidden/event correspondence.
    if shuffle:
        for p in keys:states[p][1:]=states[p][1:][rng.permutation(len(p))]
    def fit(keys,d,k=None,prepared=None):
        if prepared is not None:
            z,h,embed=prepared
            return make(k,keys,z,h,embed)
        ws=[]
        for n in range(1,d+1):
            for u in itertools.product((0,1),repeat=n):
                hh=[];yy=[]
                for p in keys:
                    for i in range(len(p)-n+1):
                        if p[i:i+n]==u:hh.append(states[p][i]);yy.append(o.cache[p][i+n-1])
                if not hh:continue
                x=np.c_[np.array(hh),np.ones(len(hh))];y=np.array(yy);reg=.1*np.eye(w+1);reg[-1,-1]=.001;ws.append(np.linalg.solve(x.T@x+reg,x.T@y))
        if not ws:raise ValueError('no suffix observations')
        W=np.array(ws).T
        def embed(h):return np.clip(np.c_[h,np.ones(len(h))]@W,-.5,1.5)
        z={p:embed(states[p]) for p in keys};h=np.concatenate(list(z.values()))
        if k is None:return z,h,embed
        return make(k,keys,z,h,embed)
    def make(k,keys,z,h,embed):
        km=KMeans(k,n_init=3,random_state=seed).fit(h);counts=np.zeros((k,2,k,2),dtype=int);start=km.predict(embed(np.zeros((1,w))))[0]
        for p in keys:
            a=km.predict(z[p]);np.add.at(counts,(a[:-1],np.array(p),a[1:],np.array(o.cache[p])),1)
        v=counts.reshape(k,2,k*2).argmax(-1);tt=v//2;yy=v%2
        for s,b in zip(*np.where(counts.sum((2,3))==0)):tt[s,b]=s
        return Machine(tt,yy,start)
    scores=[]
    for d in (1,2,3):
        z,h,embed=fit(tr,d)
        for k in range(1,min(16,len(h))+1):
            m=fit(tr,d,k,(z,h,embed));hit=tot=0
            for p in va:hit+=(m.run([p])[0][0]==o.cache[p]).sum();tot+=len(p)
            scores.append((hit/tot,d,k))
    best=max(s for s,d,k in scores);_,d,k=min((r for r in scores if r[0]>=best-.005),key=lambda r:(r[2],r[1]));return fit(keys,d,k),dict(depth=d,k=k,validation=best)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--budgets',nargs='+',type=int,default=[8,32,128]);ap.add_argument('--tasks',nargs='+',default=TASKS);a=ap.parse_args();t.set_num_threads(1);rows=[]
    for rec in json.loads((ROOT/'teachers.json').read_text()):
        task,seed=rec['task'],rec['seed']
        if task not in a.tasks or rec['qual20']['exact']<.98 or rec['qual50']['exact']<.95:continue
        m=Teacher();m.load_state_dict(t.load(ROOT/f'{task}-{seed}.pt',weights_only=True));m.eval()
        for budget in a.budgets:
            start=time.perf_counter();o=random_panel(m,budget,902)
            for arm in ('future_hidden','future_shuffled'):
                mod,meta=future(o,seed,arm.endswith('shuffled'));r=dict(task=task,seed=seed,budget=budget,arm=arm,queries=len(o.cache),teacher_steps=o.steps,**meta,**evaluation(mod,m,task,1042));rows.append(r)
            (ROOT/'future.json').write_text(json.dumps(rows,indent=2));print(task,seed,budget,[(r['arm'],r['states'],round(r['lengths']['50']['gold_exact'],3)) for r in rows[-2:]],round(time.perf_counter()-start,2),flush=True)
if __name__=='__main__':main()
