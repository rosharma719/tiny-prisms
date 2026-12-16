"""Diagnostic on existing qualified product GRUs. No gold labels for fitting.
Fork labels reveal future behavior; count added calls and compare behavioral induction
with exactly the same evidence. Oracle evaluation uses known reference only.
"""
import torch as t, numpy as np, json, time
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.linear_model import LogisticRegression
from product import Product,data,ROOT
from product_extract import future_features,evaluate,search,run,ridge
from product_bottleneck import tab

def signature(a):
    a=np.asarray(a,dtype=int);return (a*2**np.arange(a.shape[-1]-1,-1,-1)).sum(-1)
def compact(a):
    _,b=np.unique(a,return_inverse=True);return b.reshape(a.shape)
def fit_classifier(z, y, zq):
    if len(np.unique(y))==1:return np.full(len(zq),y[0])
    m=LogisticRegression(C=10,max_iter=300).fit(z,y);return m.predict(zq)
def machine(st,x,y):return tab(x,y,compact(st),len(np.unique(st)))[0]
@t.no_grad()
def panel(m,K,seed):
    x,q,s,y=data(K,12,t.Generator().manual_seed(seed));p,h=m(x);full=(p>0).long().numpy();yp=np.full_like(full,-1);np.put_along_axis(yp,q.numpy()[...,None],np.take_along_axis(full,q.numpy()[...,None],-1),-1)
    hp=t.cat([t.zeros_like(h[:,:1]),h],1);s=t.cat([t.zeros_like(s[:,:1]),s],1)
    fork=(m(t.zeros(K*13,4,2,dtype=t.long),hp.reshape(-1,64)[None])[0]>0).long().reshape(K,13,4,2).numpy()
    return x.numpy(),yp,full,h.numpy(),hp.numpy(),s.numpy(),fork

def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument("--seeds",nargs="+",type=int,default=[0,1,2]);p.add_argument("--budgets",nargs="+",type=int,default=[4,8,16]);args=p.parse_args()
    t.set_num_threads(1); rows=[];cal=[];started=time.perf_counter()
    dest=ROOT/'partition_repair.json'
    if dest.exists():
        old=json.loads(dest.read_text());rows=old['rows'];cal=old['signature_depth']
    done={(r['seed'],r['K'],r['rep']) for r in rows if r['arm']=='shuffled_forks_32'}
    for seed in args.seeds:
        m=Product();m.load_state_dict(t.load(ROOT/f'product-{seed}.pt',weights_only=True));m.eval()
        qx,_,qs,qy=data(256,64,t.Generator().manual_seed(34001));qx,qs,qy=qx.numpy(),qs.numpy(),qy.numpy()
        xh,yh,fh,hh,hph,sh,forkh=panel(m,128,34002)
        for depth in (() if any(r['seed']==seed for r in cal) else (1,2,3,4)):
            z=signature(forkh[:,:,:depth,:].transpose(0,1,3,2))
            cal.append(dict(seed=seed,depth=depth,ari=[float(adjusted_rand_score(sh[...,j].flatten(),z[...,j].flatten())) for j in (0,1)],classes=[len(np.unique(z[...,j])) for j in (0,1)]))
        for K in args.budgets:
            for rep in range(3):
                if (seed,K,rep) in done:continue
                x,y,full,h,hp,s,forks=panel(m,K,35000+rep)
                sig=signature(forks[:,:,:3,:].transpose(0,1,3,2));sigq=signature(forkh[:,:,:3,:].transpose(0,1,3,2));rng=np.random.default_rng(9400+rep)
                def record(arm,ms,stats=None,extra=0,replay=0):
                    v=evaluate(ms,qx,qy,qs);rows.append(dict(seed=seed,K=K,rep=rep,arm=arm,added_forks=extra,added_suffix_bits=extra*6,cached_steps=extra*3,replay_steps=int(replay),stats=stats,**v))
                ms=[search(x[...,j],y[...,j,None],2,seed) for j in (0,1)];record('passive_behavior',ms)
                ms=[machine(sig[...,j],x[...,j],y[...,j]) for j in (0,1)];record('all_actual_forks',ms,extra=K*13,replay=K*sum(i+3 for i in range(13)))
                # Same passive future readouts, differ only quantization, no state count supplied.
                for arm in ('passive_hard','passive_soft_oracle_k'):
                    ms=[];stats=[]
                    for j,d in enumerate((3,5)):
                        z=future_features(x,y,h,np.arange(K),j,3)
                        if arm=='passive_hard':a=signature(z>=.5)
                        else:a=KMeans(d,n_init=5,random_state=seed).fit_predict(z.reshape(-1,z.shape[-1])).reshape(K,13)
                        a=compact(a);ma,st=tab(x[...,j],y[...,j],a,int(a.max()+1));ms.append(ma);st['ari']=float(adjusted_rand_score(s[...,j].flatten(),a.flatten()));stats.append(st)
                    record(arm,ms,stats)
                # Label a fixed number of distinct observed prefixes. Duplicate empty prefixes not sampled.
                unique={}
                for i in range(K):
                    for l in range(13):unique.setdefault(tuple((2*x[i,:l,0]+x[i,:l,1]).tolist()),(i,l))
                coords=np.array(list(unique.values()));order=rng.permutation(len(coords));coords=coords[order]
                for B in (4,8,16,32):
                    ij=coords[:B];n=len(ij);replay=sum(int(l)+3 for i,l in ij)
                    # Exact same extra suffix outputs for behavior-only: append queried prefixes + zeros,
                    # keep original sparse output evidence on base sequences; use -1 for unqueried prefix bits.
                    ms=[]
                    for j in (0,1):
                        # search() assumes rectangular inputs; pad shorter sequences with unknown outputs.
                        xx=np.zeros((K+n,15),int);yy=np.full((K+n,15,1),-1,int);xx[:K,:12]=x[...,j];yy[:K,:12,0]=y[...,j]
                        for k,(i,l) in enumerate(ij):xx[K+k,:l]=x[i,:l,j];yy[K+k,l:l+3,0]=forks[i,l,:3,j]
                        ms.append(search(xx,yy,2,seed,restarts=8))
                    record(f'behavior_forks_{B}',ms,extra=n,replay=replay)
                    for mode in ('hidden','shuffled'):
                        ms=[];stats=[]
                        for j in (0,1):
                            z=hp.reshape(-1,64);zq=hph.reshape(-1,64);idx=ij[:,0]*13+ij[:,1];labels=sig[...,j].reshape(-1)[idx];
                            if mode=='shuffled':labels=labels[rng.permutation(n)]
                            a=fit_classifier(z[idx],labels,z).reshape(K,13);aq=fit_classifier(z[idx],labels,zq).reshape(128,13)
                            # Use the exact observed signatures at calibrated states, not their predictions (hidden arm only).
                            if mode=='hidden':a[ij[:,0],ij[:,1]]=labels
                            st=compact(a);ma,diag=tab(x[...,j],y[...,j],st,int(st.max()+1));ms.append(ma)
                            diag.update(ari=float(adjusted_rand_score(s[...,j].flatten(),st.flatten())),future_class_accuracy=float((aq==sigq[...,j]).mean()))
                            stats.append(diag)
                        record(f'{mode}_forks_{B}',ms,stats,n,replay)
                print(seed,K,rep,'cert',[(r['arm'],r['certificate']) for r in rows[-16:] if r['certificate']],flush=True)
                (ROOT/'partition_repair.json').write_text(json.dumps(dict(rows=rows,signature_depth=cal,seconds=time.perf_counter()-started),indent=2))
if __name__=='__main__':main()
