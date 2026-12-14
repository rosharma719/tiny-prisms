"""Independent GRUs on four tasks from Michaud et al. MIPS.
Reimplemented generators from pinned upstream dataset scripts. No released weights used.
"""
import argparse,json,time
from pathlib import Path
import torch as t
from torch import nn
import torch.nn.functional as F
ROOT=Path(__file__).parent
TASKS=('div3','div5','div7','alternating3')
def gold(x,task):
    if task=='alternating3':
        z=F.pad(x,(2,0));return ((z[:,:-2]!=z[:,1:-1])&(z[:,1:-1]!=z[:,2:])).long()
    d=int(task[3:]);r=t.zeros(len(x),dtype=t.long,device=x.device);ys=[]
    for c in x.T:
        z=2*r+c;ys.append(z//d);r=z%d
    return t.stack(ys,1)
class Teacher(nn.Module):
    def __init__(self,w=24):
        super().__init__();self.rnn=nn.GRU(2,w,batch_first=True);self.head=nn.Linear(w,2);self.width=w
    def forward(self,x,h=None):
        z,_=self.rnn(F.one_hot(x,2).float(),h);return self.head(z),z
    def step(self,h,b):
        l,z=self(b[:,None],h[None]);return l[:,0].argmax(-1),z[:,0]
@t.no_grad()
def evaluate(m,x,task):
    y=gold(x,task);p=m(x)[0].argmax(-1);return dict(token=float((p==y).float().mean()),exact=float((p==y).all(1).float().mean()))
def main():
    p=argparse.ArgumentParser();p.add_argument('--mixed',action='store_true');p.add_argument('--steps',type=int,default=3000);p.add_argument('--seeds',nargs='+',type=int,default=[0,1,2]);p.add_argument('--tasks',nargs='+',default=TASKS);a=p.parse_args();t.set_num_threads(1);rows=[]
    for task in a.tasks:
      for seed in a.seeds:
        t.manual_seed(seed);g=t.Generator().manual_seed(seed+123);m=Teacher();o=t.optim.AdamW(m.parameters(),lr=.004);start=time.perf_counter();val=t.randint(2,(512,10),generator=t.Generator().manual_seed(991));fit=[]
        for step in range(1,a.steps+1):
            L=[10,20,40][step%3] if a.mixed else 10;x=t.randint(2,(128,L),generator=g);y=gold(x,task);l=m(x)[0];loss=F.cross_entropy(l.flatten(0,1),y.flatten());o.zero_grad();loss.backward();o.step()
            if step%200==0 or step==a.steps:
                v=evaluate(m,val,task);fit.append(dict(step=step,validation=v));
                if v['exact']>=.998 and (not a.mixed or evaluate(m,t.randint(2,(512,50),generator=t.Generator().manual_seed(992)),task)['exact']>=.998):break
        q=t.randint(2,(1024,20),generator=t.Generator().manual_seed(1531));ql=t.randint(2,(1024,50),generator=t.Generator().manual_seed(1532));r=dict(task=task,seed=seed,steps=step,fit=fit,qual20=evaluate(m,q,task),qual50=evaluate(m,ql,task),seconds=time.perf_counter()-start);rows.append(r);t.save(m.state_dict(),ROOT/f'{task}-{seed}.pt');(ROOT/'teachers.json').write_text(json.dumps(rows,indent=2));print(task,seed,step,r['qual20'],r['qual50'],round(r['seconds'],2),flush=True)
if __name__=='__main__':main()
