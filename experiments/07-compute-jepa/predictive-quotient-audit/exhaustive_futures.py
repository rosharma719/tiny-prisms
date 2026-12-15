"""Enumerate all 4^5 suffixes for a fixed edit panel. Not a global proof of RNN.
Compare clean, native recombined, and rank-8 write. No training or selection.
"""
import torch as t, itertools, json
from product import Product,data,ROOT
from product_interchange import Interchange
from product_causal import continuations

@t.no_grad()
def test(m,op,seed,L,depth=5,N=128):
    g=t.Generator().manual_seed(seed);a,_,sa,_=data(N*8,L,g);b,_,sb,_=data(N*8,L,g);s,u=sa[:,-1],sb[:,-1];j=t.arange(len(a))%2;i=t.arange(len(a));rows=[]
    # Include cases where the abstract edit is a no-op but the donor's other register differs.
    for name,mask in [('changed',(s[i,j]!=u[i,j])&(s[i,1-j]!=u[i,1-j])),('noop',(s[i,j]==u[i,j])&(s[i,1-j]!=u[i,1-j]))]:
        ix=mask.nonzero().flatten()[:N];a0,b0,ss,uu,jj=[v[ix] for v in (a,b,s,u,j)];ii=t.arange(N);mix=a0.clone();mix[ii,:,jj]=b0[ii,:,jj];state=ss.clone();state[ii,jj]=uu[ii,jj]
        h=m(a0)[1][:,-1];hd=m(b0)[1][:,-1];hm=m(mix)[1][:,-1];he=op(h,hd,jj)
        futures=t.tensor(list(itertools.product(range(4),repeat=depth)));f=t.stack([futures//2,futures%2],-1);Q=len(f);fail={arm:t.zeros(N,Q,dtype=t.bool) for arm in ('clean','oracle','edit')}
        for start in range(0,N*Q,4096):
            k=t.arange(start,min(start+4096,N*Q));p,q=k//Q,k%Q;x=f[q]
            for arm,hh,st in [('clean',h,ss),('oracle',hm,state),('edit',he,state)]:
                y=(m(x,hh[p][None])[0]>0).long();gold=continuations(x,st[p]);fail[arm][p,q]=~(y==gold).all((1,2))
        clean_valid=~fail['clean'].any(1)&~fail['oracle'].any(1);bad=fail['edit'].any(1);idx=(bad&clean_valid).nonzero().flatten();counter=None
        if len(idx):
            e=int(idx[0]);q=int(fail['edit'][e].nonzero().flatten()[0]);counter=dict(base_prefix=a0[e].tolist(),donor_prefix=b0[e].tolist(),variable=int(jj[e]),base_state=ss[e].tolist(),target_state=state[e].tolist(),suffix=f[q].tolist(),pred=(m(f[q:q+1],he[e:e+1][None])[0]>0).long()[0].tolist(),expected=continuations(f[q:q+1],state[e:e+1])[0].tolist())
        rows.append(dict(kind=name,depth=depth,pairs=N,words=Q,all_futures_exact={arm:float((~x.any(1)).float().mean()) for arm,x in fail.items()},per_word_exact={arm:float((~x).float().mean()) for arm,x in fail.items()},eligible=int(clean_valid.sum()),fail_on_eligible=int((bad&clean_valid).sum()),counterexample=counter))
    return rows

def main():
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument("--seeds",nargs="+",type=int,default=[0,1,2]);args=ap.parse_args()
    t.set_num_threads(1);dest=ROOT/"exhaustive_futures.json";rows=json.loads(dest.read_text())["rows"] if dest.exists() else []
    for seed in args.seeds:
        rows=[r for r in rows if r["seed"]!=seed]
        m=Product();m.load_state_dict(t.load(ROOT/f'product-{seed}.pt',weights_only=True));m.eval();op=Interchange(rank=8);op.load_state_dict(t.load(ROOT/f'interchange-{seed}.pt',weights_only=True));op.eval()
        for L in (4,16):
            for row in test(m,op,92111,L):
                row.update(seed=seed,prefix_length=L);rows.append(row);print(seed,L,row['kind'],row['all_futures_exact'],row['fail_on_eligible'],flush=True)
        dest.write_text(json.dumps(dict(rows=rows),indent=2))
if __name__=='__main__':main()
