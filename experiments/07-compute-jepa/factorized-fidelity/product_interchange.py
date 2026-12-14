"""Train a selective interchange operator with actual counterfactual continuation targets.
Teacher frozen. Oracle abstract labels/prefix recombination used only for generating edit targets.
Compare same training evidence and parameter count for state-fit vs causal-fit operators.
"""
import torch as t, torch.nn.functional as F, torch.nn as nn,json,time
from product import Product,data,ROOT
from product_causal import continuations,onehot

def sample(m,n,seed,L=16,suffix=16):
    g=t.Generator().manual_seed(seed);a,_,sa,_=data(n*3,L,g);b,_,sb,_=data(n*3,L,g);j=t.arange(len(a))%2;sa=sa[:,-1];sb=sb[:,-1];sel=(sa!=sb).all(-1).nonzero().flatten()[:n];a,b,j,sa,sb=a[sel],b[sel],j[sel],sa[sel],sb[sel];assert len(a)==n
    x,_,_,_=data(n,suffix,g);mix=a.clone();mix[t.arange(n),:,j]=b[t.arange(n),:,j];st=sa.clone();st[t.arange(n),j]=sb[t.arange(n),j]
    with t.no_grad():ha=m(a)[1][:,-1];hb=m(b)[1][:,-1];hm=m(mix)[1][:,-1];target=m(x,hm[None])[0];clean=m(x,ha[None])[0];gold=continuations(x,st);clean_gold=continuations(x,sa)
    return dict(a=ha,b=hb,m=hm,j=j,x=x,teacher=target,clean=clean,gold=gold,clean_gold=clean_gold,base_state=sa,target_state=st)
class Interchange(nn.Module):
    def __init__(self,width=64,rank=8,kind='linear'):
        super().__init__();self.kind=kind
        if kind=='linear':self.U=nn.Parameter(t.randn(2,width,rank)*.1)
        else:self.net=nn.Sequential(nn.Linear(width*2+2,64),nn.GELU(),nn.Linear(64,width));nn.init.normal_(self.net[-1].weight,std=.01)
    def forward(self,a,b,j):
        if self.kind=='linear':
            U=t.linalg.qr(self.U)[0][j];delta=(a-b).unsqueeze(1);return a-(delta@U@U.transpose(1,2)).squeeze(1)
        return a+self.net(t.cat([a,b,F.one_hot(j,2).float()],1))
@t.no_grad()
def ev(m,op,d):
    h=op(d['a'],d['b'],d['j']);p=(m(d['x'],h[None])[0]>0).long();gold=d['gold'];change=gold!=d['clean_gold'];off=~F.one_hot(d['j'],2).bool()[:,None,:].expand_as(gold);sel=(d['target_state'][:,0]==1)&(d['target_state'][:,1]==2)
    return dict(exact=float((p==gold).all((1,2)).float().mean()),changed=float((p[change]==gold[change]).float().mean()),unaffected=float((p[off]==d['clean_gold'][off]).float().mean()),native_mse=float((h-d['m']).square().mean()),held_combo_exact=float((p[sel]==gold[sel]).all((1,2)).float().mean()) if sel.any() else None)
def main():
    t.set_num_threads(1);rows=[]
    for rec in json.loads((ROOT/'product_teachers.json').read_text()):
        seed=rec['seed'];m=Product();m.load_state_dict(t.load(ROOT/f'product-{seed}.pt',weights_only=True));m.eval().requires_grad_(False)
        if rec['qualification']['exact']<.99:continue
        test=sample(m,384,5512,16,16);long=sample(m,384,5513,24,64);pool=sample(m,512,3312,12,12);valid=~((pool['target_state'][:,0]==1)&(pool['target_state'][:,1]==2));pool={k:v[valid] for k,v in pool.items()}
        for K in [32,128]:
            train={k:v[:K] for k,v in pool.items()}
            for kind in ('linear','mlp'):
                for objective in ('state','causal'):
                    t.manual_seed(seed);op=Interchange(kind=kind);o=t.optim.AdamW(op.parameters(),lr=.006 if kind=='linear' else .002);g=t.Generator().manual_seed(seed+88);start=time.perf_counter()
                    for step in range(1,501):
                        ix=t.randint(K,(32,),generator=g);d={k:v[ix] for k,v in train.items()};h=op(d['a'],d['b'],d['j']);loss=(h-d['m']).square().mean() if objective=='state' else F.binary_cross_entropy_with_logits(m(d['x'],h[None])[0],d['teacher'].sigmoid());o.zero_grad();loss.backward();o.step()
                        if step in [50,150,500]:
                            row=dict(seed=seed,K=K,kind=kind,objective=objective,step=step,seconds=time.perf_counter()-start,params=sum(p.numel() for p in op.parameters()),fit=ev(m,op,train),test=ev(m,op,test),long=ev(m,op,long));rows.append(row);print(seed,K,kind,objective,step,round(row['test']['exact'],3),round(row['long']['exact'],3),flush=True)
                    assert not any(p.grad is not None for p in m.parameters())
                    (ROOT/'product_interchange.json').write_text(json.dumps(rows,indent=2))
if __name__=='__main__':main()
