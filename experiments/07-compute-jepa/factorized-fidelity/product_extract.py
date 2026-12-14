"""Product of two MIPS division tasks. No true states used for extraction.
Partial output labels (-1 means unobserved). Known input/output factorization supplied to both
factored extractors; joint behavioral control does not receive it. No candidate divisors supplied.
"""
import numpy as np, torch as t, json, random,time,itertools
from collections import Counter
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from product import Product,data,ROOT

def merge_machine(seqs,labels,alphabet):
    edges={};prefix={():0};n=1;outdim=labels.shape[-1]
    def combine(x,y):
        if any(a>=0 and b>=0 and a!=b for a,b in zip(x,y)):return None
        return tuple(max(a,b) for a,b in zip(x,y))
    for p,ys in zip(seqs,labels):
        p=tuple(p)
        for i,b in enumerate(p):
            a=p[:i];c=p[:i+1]
            if c not in prefix:prefix[c]=n;n+=1
            k=(prefix[a],b);v=(prefix[c],tuple(ys[i]))
            if k in edges:
                z=combine(edges[k][1],v[1]);assert z is not None;v=(v[0],z)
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
                    r,z=seen[k];yy=combine(z,y)
                    if yy is None:return None
                    if r!=v[0]:todo.append((r,v[0]))
                    seen[k]=(r,yy)
                else:seen[k]=v
        return seen
    red={0}
    while True:
        blue=sorted({q for (s,b),(q,y) in edges.items() if s in red and q not in red})
        if not blue:break
        b=blue[0]
        for r in sorted(red):
            e=merge(edges,red,r,b)
            if e is not None:edges=e;break
        else:red.add(b)
    keys=sorted({0}|{s for s,b in edges}|{q for q,y in edges.values()});idx={s:i for i,s in enumerate(keys)}
    tr=[];out=[]
    for s in keys:
        tr.append([idx[edges.get((s,b),(s,(-1,)*outdim))[0]] for b in range(alphabet)])
        out.append([[max(0,v) for v in edges.get((s,b),(s,(-1,)*outdim))[1]] for b in range(alphabet)])
    return np.array(tr),np.array(out),idx[0]

def run(m,x,start=None):
    tr,o,init=m;state=np.full(len(x),init,dtype=int) if start is None else start.copy();outs=[];states=[]
    for b in x.T:outs.append(o[state,b]);state=tr[state,b];states.append(state.copy())
    return np.stack(outs,1),np.stack(states,1)

def search(x,y,alphabet,seed,restarts=8):
    rg=np.random.default_rng(seed);best=None
    for r in range(restarts):
        ids=np.arange(len(x)) if not r else rg.permutation(len(x));m=merge_machine(x[ids],y[ids],alphabet);p,_=run(m,x)
        if not (p[y>=0]==y[y>=0]).all():continue
        if best is None or len(m[0])<len(best[0]):best=m
    return best

def ridge(x,y,reg=.1):
    x=np.c_[x,np.ones(len(x))];return np.linalg.solve(x.T@x+reg*np.eye(x.shape[1]),x.T@y)

def future_features(x,y,h,ids,dep,depth):
    # Train one future readout per local bit suffix, using only observed target head bits.
    hs=np.concatenate([np.zeros_like(h[:,:1]),h],1);ws=[]
    for n in range(1,depth+1):
        for pat in itertools.product([0,1],repeat=n):
            H=[];Y=[]
            for j in ids:
                for i in range(x.shape[1]-n+1):
                    if tuple(x[j,i:i+n,dep])==pat and y[j,i+n-1,dep]>=0:
                        H.append(hs[j,i]);Y.append(y[j,i+n-1,dep])
            if len(H)>=2:ws.append(ridge(np.array(H),np.array(Y)))
    if not ws:return hs
    z=np.c_[hs.reshape(-1,h.shape[-1]),np.ones(hs.shape[0]*hs.shape[1])]@np.stack(ws,1)
    return np.clip(z,-.5,1.5).reshape(*hs.shape[:2],-1)

def cluster_fit(x,y,z,ids,k,seed):
    km=KMeans(k,n_init=3,random_state=seed).fit(z[ids].reshape(-1,z.shape[-1]));a=km.predict(z.reshape(-1,z.shape[-1])).reshape(z.shape[:2]);init=int(a[0,0]);counts=np.zeros((k,2,k),int);out=np.zeros((k,2,2),int)
    for j in ids:
        np.add.at(counts,(a[j,:-1],x[j],a[j,1:]),1)
        mask=y[j]>=0;np.add.at(out,(a[j,:-1][mask],x[j][mask],y[j][mask]),1)
    tr=counts.argmax(-1);yy=out.argmax(-1)[...,None]
    for i,j in zip(*np.where(counts.sum(-1)==0)):tr[i,j]=i
    return tr,yy,init

def hidden_extract(x,y,h,dep,seed,mode):
    rg=np.random.default_rng(seed);ids=rg.permutation(len(x));split=max(1,int(.75*len(x)));tr=ids[:split];va=ids[split:] if len(ids)>1 else ids
    raw=np.concatenate([np.zeros_like(h[:,:1]),h],1);candidates=[]
    for depth in ([0] if mode=='raw' else [1,2,3]):
        z=raw if depth==0 else future_features(x,y,h,tr,dep,depth)
        for k in range(1,min(8,len(tr)*x.shape[1])+1):
            m=cluster_fit(x[...,dep],y[...,dep],z,tr,k,seed);p,_=run(m,x[va,:,dep]);ys=y[va,:,dep];mask=ys>=0;score=float((p[...,0][mask]==ys[mask]).mean()) if mask.any() else 0
            candidates.append((score,k,depth))
    best=max(a[0] for a in candidates);_,k,depth=min((r for r in candidates if r[0]>=best-.005),key=lambda r:(r[1],r[2]));z=raw if depth==0 else future_features(x,y,h,ids,dep,depth)
    return cluster_fit(x[...,dep],y[...,dep],z,ids,k,seed)

def ref(d):
    v=np.arange(d)[:,None]*2+np.arange(2);return v%d,(v//d)[...,None],0

def verify(m,r):
    if m is None:return False
    visited=set();todo=[(m[2],r[2])]
    while todo:
        a,b=todo.pop()
        if (a,b) in visited:continue
        visited.add((a,b))
        if not np.array_equal(m[1][a],r[1][b]):return False
        todo.extend(zip(m[0][a],r[0][b]))
    return True

def evaluate(ms,x,y,st):
    if any(m is None for m in ms):return dict(exact=0.,token=0.,certificate=False,states=[])
    if len(ms)==1:p,s=run(ms[0],x[...,0]*2+x[...,1]);cert=verify(ms[0],joint_ref());states=[len(ms[0][0])];ari=float(adjusted_rand_score(st[...,0].flatten()*5+st[...,1].flatten(),s.flatten()))
    else:
        out=[run(ms[i],x[...,i]) for i in range(2)];p=np.concatenate([z[0] for z in out],-1);cert=all(verify(m,ref(d)) for m,d in zip(ms,(3,5)));states=[len(m[0]) for m in ms];ari=float(np.mean([adjusted_rand_score(st[...,i].flatten(),out[i][1].flatten()) for i in range(2)]))
    return dict(exact=float((p==y).all((1,2)).mean()),token=float((p==y).mean()),certificate=bool(cert),states=states,ari=ari)

def joint_ref():
    a,b=ref(3),ref(5);tr=[];o=[]
    for i,j in itertools.product(range(3),range(5)):
        tr.append([a[0][i,k]*5+b[0][j,l] for k,l in itertools.product(range(2),repeat=2)]);o.append([[a[1][i,k,0],b[1][j,l,0]] for k,l in itertools.product(range(2),repeat=2)])
    return np.array(tr),np.array(o),0

@t.no_grad()
def main():
    t.set_num_threads(1);rows=[];geom=[];interventions=[]
    for rec in json.loads((ROOT/'product_teachers.json').read_text()):
        seed=rec['seed'];m=Product();m.load_state_dict(t.load(ROOT/f'product-{seed}.pt',weights_only=True));m.eval()
        if rec['qualification']['exact']<.99:print('skip',seed,rec['qualification'],flush=True);continue
        x,q,s,y=data(256,64,t.Generator().manual_seed(1400));xq,sq,yq=x.numpy(),s.numpy(),y.numpy()
        for K in (4,8,16,32,64):
            for rep in range(3):
                x,q,s,y=data(K,12,t.Generator().manual_seed(7100+rep));p,h=m(x);full=(p>0).long().numpy();yp=np.full_like(full,-1);np.put_along_axis(yp,q.numpy()[...,None],np.take_along_axis(full,q.numpy()[...,None],-1),-1);x=x.numpy();h=h.numpy()
                arms={}
                for arm in ('factored_behavior','factored_full','joint_behavior','raw_hidden','future_hidden','shuffled_future'):
                    start=time.perf_counter()
                    if arm=='joint_behavior':
                        # Joint prefix tree can be expensive at K=64; limit to low-data qualification.
                        if K>16:continue
                        ms=[search(x[...,0]*2+x[...,1],yp,4,seed,restarts=4)]
                    elif arm in ('factored_behavior','factored_full'):
                        yy=full if arm=='factored_full' else yp;ms=[search(x[...,j],yy[...,j,None],2,seed) for j in range(2)]
                    else:
                        hh=h if arm!='shuffled_future' else h.reshape(-1,h.shape[-1])[np.random.default_rng(seed+rep).permutation(K*12)].reshape(h.shape)
                        ms=[hidden_extract(x,yp,hh,j,seed,'raw' if arm=='raw_hidden' else 'future') for j in range(2)]
                    r=dict(seed=seed,K=K,rep=rep,arm=arm,seconds=time.perf_counter()-start,**evaluate(ms,xq,yq,sq));rows.append(r);arms[arm]=round(r['exact'],3)
                print(seed,K,rep,arms,flush=True);(ROOT/'product_extraction.json').write_text(json.dumps(rows,indent=2))
if __name__=='__main__':main()
