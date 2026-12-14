"""Rank and composition audit of the qualified interchange interface; cross-seed transport.
Same task family, not novel operation acquisition. State-fit edit targets are privileged.
"""
import torch as t, torch.nn.functional as F, json,time,itertools
from product import Product,data,ROOT
from product_interchange import Interchange,sample,ev
from product_causal import continuations
from collections import defaultdict

def train(m,seed,K,rank,objective='state'):
    pool=sample(m,512,3312,12,12);valid=~((pool['target_state'][:,0]==1)&(pool['target_state'][:,1]==2));pool={k:v[valid][:K] for k,v in pool.items()};t.manual_seed(seed);op=Interchange(rank=rank);opt=t.optim.AdamW(op.parameters(),lr=.006);g=t.Generator().manual_seed(seed+88)
    for step in range(500):
        i=t.randint(K,(32,),generator=g);d={k:v[i] for k,v in pool.items()};h=op(d['a'],d['b'],d['j']);loss=(h-d['m']).square().mean()
        if objective=='hybrid':loss=loss+.1*F.binary_cross_entropy_with_logits(m(d['x'],h[None])[0],d['teacher'].sigmoid())
        opt.zero_grad();loss.backward();opt.step()
    return op.eval()
@t.no_grad()
def compose(m,op,seed):
    g=t.Generator().manual_seed(seed);n=384;x,_,s,_=data(n*3,16,g);d1,_,s1,_=data(n*3,16,g);d2,_,s2,_=data(n*3,16,g);s,s1,s2=s[:,-1],s1[:,-1],s2[:,-1];sel=((s[:,0]!=s1[:,0])&(s[:,1]!=s2[:,1])).nonzero().flatten()[:n];x,d1,d2,s,s1,s2=[v[sel] for v in (x,d1,d2,s,s1,s2)];a=m(x)[1][:,-1];b=m(d1)[1][:,-1];c=m(d2)[1][:,-1];j0=t.zeros(n,dtype=t.long);j1=t.ones(n,dtype=t.long);f,_,_,_=data(n,32,g);gold=continuations(f,t.stack([s1[:,0],s2[:,1]],1));v0=op(op(a,b,j0),c,j1);v1=op(op(a,c,j1),b,j0);p0=(m(f,v0[None])[0]>0).long();p1=(m(f,v1[None])[0]>0).long();return dict(two_edits_exact=float((p0==gold).all((1,2)).float().mean()),reverse_exact=float((p1==gold).all((1,2)).float().mean()),order_agreement=float((p0==p1).all((1,2)).float().mean()))

def affine(x,y):
    mx=x.mean(0);my=y.mean(0);xx=x-mx;w=t.linalg.solve(xx.T@xx+.1*t.eye(x.shape[1]),xx.T@(y-my));return lambda v:(v-mx)@w+my
@t.no_grad()
def transport(src,tgt,op,seed,K,shuffle=False):
    a,_,s,_=data(K,12,t.Generator().manual_seed(887));H=src(a)[1].flatten(0,1);G=tgt(a)[1].flatten(0,1)
    if shuffle:H=H[t.randperm(len(H),generator=t.Generator().manual_seed(883))]
    tosrc=affine(G,H);totgt=affine(H,G);test=sample(tgt,384,5512,16,16)
    def translated(a,b,j):
        sa,sb=tosrc(a),tosrc(b);return a+totgt(op(sa,sb,j))-totgt(sa)
    return ev(tgt,translated,test)

def main():
    t.set_num_threads(1);models={};ops={};rows=[];trans=[]
    for rec in json.loads((ROOT/'product_teachers.json').read_text()):
        seed=rec['seed'];m=Product();m.load_state_dict(t.load(ROOT/f'product-{seed}.pt',weights_only=True));m.eval().requires_grad_(False);models[seed]=m;test=sample(m,384,5512,16,16);long=sample(m,384,5513,24,64)
        for rank,objective in [(1,'state'),(2,'state'),(4,'state'),(8,'state'),(16,'state'),(32,'state'),(8,'hybrid')]:
            start=time.perf_counter();op=train(m,seed,128,rank,objective);row=dict(seed=seed,rank=rank,objective=objective,test=ev(m,op,test),long=ev(m,op,long),composition=compose(m,op,8501),seconds=time.perf_counter()-start);rows.append(row);print(seed,rank,objective,row['test']['exact'],row['composition'],flush=True)
            if rank==8 and objective=='state':ops[seed]=op;t.save(op.state_dict(),ROOT/f'interchange-{seed}.pt')
    for a,b in itertools.permutations(models,2):
        for K in (4,16,64,256):
            for shuffled in (False,True):trans.append(dict(source=a,target=b,K=K,shuffled=shuffled,**transport(models[a],models[b],ops[a],b,K,shuffled)))
    (ROOT/'transfer.json').write_text(json.dumps(dict(rank=rows,transport=trans),indent=2))
if __name__=='__main__':main()
