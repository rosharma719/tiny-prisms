"""Oracle-label diagnostic: can we express a selective abstract register substitution
as a native hidden-state edit, without training on any intervention outcomes?
This is not unsupervised discovery. Both streams' true states supplied for alignment.
"""
import torch as t, torch.nn.functional as F, numpy as np, json,itertools
from product import Product,data,ROOT

def ridge(X,Y,reg=.1):return t.linalg.solve(X.T@X+reg*t.eye(X.shape[1]),X.T@Y)
def onehot(s):return t.cat([F.one_hot(s[...,0],3),F.one_hot(s[...,1],5)],-1).float()
def joint(s):return F.one_hot(s[...,0]*5+s[...,1],15).float()
def continuations(x,s):
    r=s.clone();ys=[];d=t.tensor([3,5]);
    for b in x.unbind(1):z=2*r+b;ys.append(z//d);r=z%d
    return t.stack(ys,1)
@t.no_grad()
def main():
    t.set_num_threads(1);rows=[];geom=[]
    for rec in json.loads((ROOT/'product_teachers.json').read_text()):
        seed=rec['seed'];m=Product();m.load_state_dict(t.load(ROOT/f'product-{seed}.pt',weights_only=True));m.eval()
        if rec['qualification']['exact']<.99:continue
        g=t.Generator().manual_seed(851);x,_,s,_=data(1536,16,g);_,h=m(x);b=h[:,-1];base=s[:,-1];xd,_,sd,_=data(1536,16,g);_,hd=m(xd);donor=sd[:,-1];ix=(base!=donor).all(-1);x,xd,b,base,hd,donor=x[ix],xd[ix],b[ix],base[ix],hd[ix,-1],donor[ix];n=len(b);j=t.arange(n)%2;target=base.clone();target[t.arange(n),j]=donor[t.arange(n),j];future,_,_,_=data(n,16,g);gold=continuations(future,target);clean_gold=continuations(future,base);clean=(m(future,b[None])[0]>0).long();changed=gold!=clean_gold;affected=F.one_hot(j,2).bool()[:,None,:].expand_as(gold)
        recombined=x.clone();recombined[t.arange(n),:,j]=xd[t.arange(n),:,j];oracle=m(recombined)[1][:,-1]
        def measure(method,edit):
            pred=(m(future,edit[None])[0]>0).long();return dict(method=method,exact=float((pred==gold).all((1,2)).float().mean()),changed_accuracy=float((pred[changed]==gold[changed]).float().mean()),unaffected_accuracy=float((pred[~affected]==clean[~affected]).float().mean()),delta_norm=float((edit-b).norm(dim=-1).mean()),clean_exact=float((clean==clean_gold).all((1,2)).float().mean()),count=n)
        for K in (4,16,64,256):
            a,_,ss,_=data(K,12,t.Generator().manual_seed(762));_,hh=m(a);H=hh.flatten(0,1);S=ss.flatten(0,1);X=t.cat([H,t.ones(len(H),1)],-1);probe=ridge(X,onehot(S));pred=t.cat([b,t.ones(n,1)],-1)@probe;acc=[float((pred[:,:3].argmax(-1)==base[:,0]).float().mean()),float((pred[:,3:].argmax(-1)==base[:,1]).float().mean())]
            # Test whether linear state probes extrapolate to an unseen combination of registers.
            hold=(S[:,0]==1)&(S[:,1]==2);sel=(base[:,0]==1)&(base[:,1]==2);w=ridge(X[~hold],onehot(S[~hold]));p=t.cat([b,t.ones(n,1)],-1)[sel]@w;held_combo=[float((p[:,:3].argmax(-1)==base[sel,0]).float().mean()),float((p[:,3:].argmax(-1)==base[sel,1]).float().mean())]
            geom.append(dict(seed=seed,K=K,linear_probe=acc,held_combo=held_combo,distinct_joint=len(joint(S).unique(dim=0)),hidden_rank=int(t.linalg.matrix_rank(H).item())))
            variants={'sham':b,'whole_donor':hd,'recombined_prefix_oracle':oracle}
            W=ridge(onehot(S),H,.01);variants['additive_delta']=b+(onehot(target)-onehot(base))@W
            Wj=ridge(joint(S),H,.01);variants['joint_delta']=b+(joint(target)-joint(base))@Wj
            # Minimum-norm displacement of linear readouts, explicitly preserving other register.
            # For categorical targets use observed average probe scores per true class pair.
            U=probe[:-1];delta=(onehot(target)-onehot(base))@t.linalg.pinv(U);variants['linear_probe_edit']=b+delta
            noise=t.randn(delta.shape,generator=g);variants['norm_matched_random']=b+noise/noise.norm(dim=1,keepdim=True).clamp_min(1e-8)*delta.norm(dim=1,keepdim=True)
            # Orthogonal subspace interchange, inferred only from the difference of class means.
            # Test both naive and projected against the other register's mean directions.
            for orth in [False,True]:
                new=b.clone()
                for k in (0,1):
                    V=W[:3] if k==0 else W[3:];O=W[3:] if k==0 else W[:3];V=V-V.mean(0);O=O-O.mean(0)
                    if orth:
                        _,so,vo=t.linalg.svd(O,full_matrices=False);Q=vo[:int((so>1e-5).sum())].T;V=V-V@Q@Q.T
                    _,sv,vv=t.linalg.svd(V,full_matrices=False);U=vv[:int((sv>1e-5).sum())].T;mask=j==k;new[mask]=b[mask]+(hd[mask]-b[mask])@U@U.T
                variants['orthogonal_swap' if orth else 'mean_subspace_swap']=new
            for name,v in variants.items():rows.append(dict(seed=seed,K=K,**measure(name,v)))
        print('done',seed,flush=True)
    (ROOT/'product_causal.json').write_text(json.dumps(dict(edits=rows,geometry=geom),indent=2))
if __name__=='__main__':main()
