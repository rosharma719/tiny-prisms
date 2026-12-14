"""Two interacting? independent MIPS long-division registers, with sparse output supervision.
No state labels for teacher training; shared GRU. Diagnose teacher competence separately.
"""
import torch as t, torch.nn as nn, torch.nn.functional as F, json,time,argparse
from pathlib import Path
ROOT=Path(__file__).parent

def data(n,L,g,divs=(3,5)):
    x=t.randint(2,(n,L,2),generator=g);q=t.randint(2,(n,L),generator=g);r=t.zeros(n,2,dtype=t.long);d=t.tensor(divs);ss=[];ys=[]
    for b in x.unbind(1):
        z=2*r+b;ys.append(z//d);r=z%d;ss.append(r)
    return x,q,t.stack(ss,1),t.stack(ys,1)
class Product(nn.Module):
    def __init__(self,width=64):super().__init__();self.width=width;self.rnn=nn.GRU(4,width,batch_first=True);self.head=nn.Linear(width,2)
    def forward(self,x,h=None):
        z,_=self.rnn(F.one_hot(x[...,0]*2+x[...,1],4).float(),h);return self.head(z),z
@t.no_grad()
def ev(m,seed,divs,L):
    x,q,s,y=data(512,L,t.Generator().manual_seed(seed),divs);p,h=m(x);v=(p>0)==y;return dict(token=float(v.float().mean()),exact=float(v.all(-1).all(-1).float().mean()),heads=v.float().mean((0,1)).tolist())
def fit(seed,steps,divs):
    t.manual_seed(seed);g=t.Generator().manual_seed(seed+100);m=Product();o=t.optim.AdamW(m.parameters(),lr=.004);start=time.time();rows=[]
    for step in range(1,steps+1):
        L=[10,20,40][step%3];x,q,s,y=data(128,L,g,divs);p,h=m(x);loss=F.binary_cross_entropy_with_logits(p.gather(-1,q[...,None]),y.gather(-1,q[...,None]).float());o.zero_grad();loss.backward();t.nn.utils.clip_grad_norm_(m.parameters(),1);o.step()
        if step in [250,500,1000,1500,2000,2500,3000,steps]:
            v=ev(m,991,divs,50);rows.append(dict(step=step,loss=float(loss.detach()),**v));print(seed,step,v,flush=True)
            if v['exact']>=.99:break
    t.save(m.state_dict(),ROOT/f'product-{seed}.pt');return dict(seed=seed,divs=divs,curve=rows,qualification=ev(m,993,divs,100),seconds=time.time()-start)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--steps',type=int,default=2500);ap.add_argument('--seeds',type=int,nargs='+',default=[0,1,2]);a=ap.parse_args();t.set_num_threads(2);rows=[]
    for seed in a.seeds:rows.append(fit(seed,a.steps,(3,5)));(ROOT/'product_teachers.json').write_text(json.dumps(rows,indent=2))
