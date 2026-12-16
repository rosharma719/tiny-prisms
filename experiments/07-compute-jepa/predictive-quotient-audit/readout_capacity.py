"""Separate predictive-label data insufficiency from linear readout restriction.
Actual teacher fork labels only; no gold state supervision. Same calibration prefixes for
linear and nonlinear, held-out trajectories, same fixed table estimator. Not a matched-cost
behavior comparison; this is an upper-bound diagnostic.
"""
import torch as t, numpy as np,json
from sklearn.linear_model import LogisticRegression
from product import Product,data,ROOT
from product_extract import evaluate
from partition_repair import panel,signature,compact,machine
from sklearn.metrics import adjusted_rand_score

def main():
    t.set_num_threads(1);rows=[]
    for seed in range(3):
        m=Product();m.load_state_dict(t.load(ROOT/f'product-{seed}.pt',weights_only=True));m.eval();x,y,full,h,hp,s,fork=panel(m,160,50001);sg=signature(fork[:,:,:3,:].transpose(0,1,3,2));z=hp.reshape(-1,64)
        coords={}
        for i in range(len(x)):
            for l in range(13):coords.setdefault(tuple((2*x[i,:l,0]+x[i,:l,1]).tolist()),i*13+l)
        ix=np.random.default_rng(5511).permutation(list(coords.values()));x2,y2,_,_,hp2,s2,fork2=panel(m,64,50002);sg2=signature(fork2[:,:,:3,:].transpose(0,1,3,2));z2=hp2.reshape(-1,64)
        with t.no_grad():
            x3,_,s3,y3=data(128,64,t.Generator().manual_seed(50003));hh=m(x3)[1];zp=hh.reshape(-1,64);f=(m(t.zeros(len(zp),3,2,dtype=t.long),zp[None])[0]>0).long().reshape(128,64,3,2).numpy();sg3=signature(f.transpose(0,1,3,2));z3=zp.numpy();qx,_,qs,qy=data(256,64,t.Generator().manual_seed(50004));qx,qs,qy=qx.numpy(),qs.numpy(),qy.numpy()
        for B in (32,128,512,1536):
            ids=ix[:B]
            for mode in ('linear','nonlinear'):
                ms=[];fixed=[];stats=[]
                for j in (0,1):
                    lab=sg[...,j].reshape(-1)[ids];values,lab=np.unique(lab,return_inverse=True)
                    if mode=='linear':
                        model=LogisticRegression(C=10,max_iter=400).fit(z[ids],lab);predict=lambda w:values[model.predict(w)]
                    else:
                        t.manual_seed(seed);model=t.nn.Sequential(t.nn.Linear(64,64),t.nn.GELU(),t.nn.Linear(64,len(values)));opt=t.optim.AdamW(model.parameters(),lr=.003);g=t.Generator().manual_seed(5512);Z=t.from_numpy(z[ids]);Y=t.from_numpy(lab)
                        for step in range(300):
                            i=t.randint(len(Z),(64,),generator=g);loss=t.nn.functional.cross_entropy(model(Z[i]),Y[i]);opt.zero_grad();loss.backward();opt.step()
                        def predict(w):
                            with t.no_grad():return values[model(t.from_numpy(w)).argmax(-1).numpy()]
                    a=predict(z2).reshape(sg2.shape[:2]);b=predict(z3).reshape(sg3.shape[:2]);ms.append(machine(a,x2[...,j],y2[...,j]));ac=a.copy();ac[:,0]=sg[0,0,j];fixed.append(machine(ac,x2[...,j],y2[...,j]));stats.append(dict(empty_correct=bool(a[0,0]==sg2[0,0,j]),nonempty_accuracy=float((a[:,1:]==sg2[:,1:,j]).mean()),fit=float((predict(z[ids])==sg[...,j].reshape(-1)[ids]).mean()),in_domain=float((a==sg2[...,j]).mean()),long=float((b==sg3[...,j]).mean()),ari=float(adjusted_rand_score(a.flatten(),s2[...,j].flatten()))))
                r=dict(seed=seed,B=len(ids),mode=mode,stats=stats,anchored=evaluate(fixed,qx,qy,qs),empty_anchor_extra_fork=int(0 not in ids),**evaluate(ms,qx,qy,qs));rows.append(r);print(seed,B,mode,[(round(v['in_domain'],3),round(v['long'],3)) for v in stats],r['certificate'],r['anchored']['certificate'],flush=True)
    (ROOT/'readout_capacity.json').write_text(json.dumps(rows,indent=2))
if __name__=='__main__':main()
