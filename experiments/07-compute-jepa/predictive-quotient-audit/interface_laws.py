"""Stress test archived rank-8 edit operators without refitting; held-out history lengths.
Check semantic vs native idempotence, no-op, overwrite and commutativity.
"""
import torch as t, numpy as np,json,time
from product import Product,data,ROOT
from product_interchange import Interchange
from product_causal import continuations

def exact(p,q):return float((p==q).all((1,2)).float().mean())
@t.no_grad()
def test(m,op,seed,L1,L2,N=384):
    g=t.Generator().manual_seed(seed);n=N*8;aa,_,sa,_=data(n,L1,g);bb,_,sb,_=data(n,L2,g);cc,_,sc,_=data(n,L2,g);s,u,v=sa[:,-1],sb[:,-1],sc[:,-1];j=t.arange(n)%2;i=t.arange(n);both=(s[i,j]!=u[i,j])&(s[i,1-j]!=u[i,1-j]);noop=(s[i,j]==u[i,j])&(s[i,1-j]!=u[i,1-j]);f,_,_,_=data(N,64,g)
    def calc(mask):
        ix=mask.nonzero().flatten()[:N];assert len(ix)==N
        a=m(aa[ix])[1][:,-1];b=m(bb[ix])[1][:,-1];c=m(cc[ix])[1][:,-1];ss,uu,vv,jj=[z[ix] for z in (s,u,v,j)];ii=t.arange(N)
        y=lambda h:(m(f,h[None])[0]>0).long();go=lambda z:continuations(f,z)
        expected=ss.clone();expected[ii,jj]=uu[ii,jj];expected2=ss.clone();expected2[ii,jj]=vv[ii,jj];expectedboth=expected.clone();expectedboth[ii,1-jj]=vv[ii,1-jj]
        z=op(a,b,jj);same=op(z,b,jj);last=op(z,c,jj);direct=op(a,c,jj);ab=op(z,c,1-jj);ba=op(op(a,c,1-jj),b,jj)
        return dict(single=exact(y(z),go(expected)),clean=exact(y(a),go(ss)),repeat=exact(y(same),go(expected)),repeat_state_rmse=float((same-z).square().mean().sqrt()),overwrite=exact(y(last),go(expected2)),overwrite_state_rmse=float((last-direct).square().mean().sqrt()),both=exact(y(ab),go(expectedboth)),reverse=exact(y(ba),go(expectedboth)),order_agreement=exact(y(ab),y(ba)),commutator_state_rmse=float((ab-ba).square().mean().sqrt()),edit_state_rmse=float((z-a).square().mean().sqrt()))
    return dict(changed=calc(both),same_abstract_value=calc(noop))

def main():
    t.set_num_threads(1);rows=[];geo=[]
    for seed in range(3):
        m=Product();m.load_state_dict(t.load(ROOT/f'product-{seed}.pt',weights_only=True));m.eval().requires_grad_(False);op=Interchange(rank=8);op.load_state_dict(t.load(ROOT/f'interchange-{seed}.pt',weights_only=True));op.eval()
        U=t.linalg.qr(op.U.detach())[0];P=U@U.transpose(1,2);geo.append(dict(seed=seed,overlap_trace=float((P[0]@P[1]).trace()),max_canonical_corr=float(t.linalg.svdvals(U[0].T@U[1]).max()),commutator_fro=float((P[0]@P[1]-P[1]@P[0]).norm())))
        for L1,L2 in [(16,16),(4,4),(64,64),(4,64),(64,4),(128,128)]:
            r=dict(seed=seed,base_length=L1,donor_length=L2,**test(m,op,7710,L1,L2));rows.append(r);print(seed,L1,L2,round(r['changed']['single'],3),round(r['same_abstract_value']['single'],3),round(r['changed']['both'],3),flush=True)
    (ROOT/'interface_laws.json').write_text(json.dumps(dict(rows=rows,geometry=geo),indent=2))
if __name__=='__main__':main()
