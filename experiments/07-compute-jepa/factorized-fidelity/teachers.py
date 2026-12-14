import torch as t, torch.nn as nn, torch.nn.functional as F, json, time, argparse
from pathlib import Path
ROOT=Path(__file__).parent
MASKS=t.tensor([[1,2,4,8,3,12],[1,3,6,12,9,14],[3,5,9,7,11,13]])
D=4; A=6

def panel(family,n,length,g):
    a=t.randint(A,(n,length),generator=g);q=t.randint(D,(n,length),generator=g)
    bits=(MASKS[family][a].unsqueeze(-1)>>t.arange(D))&1
    state=bits.cumsum(1)%2;y=state.gather(-1,q.unsqueeze(-1)).squeeze(-1)
    return a,q,state,y
class Teacher(nn.Module):
    def __init__(self,width=32,kind='gru'):
        super().__init__();self.kind=kind; self.width=width
        if kind=='gru':self.gru=nn.GRU(A,width,batch_first=True)
        else:
            self.gate=nn.Embedding(A,width);self.mix=nn.Linear(width,width);self.init=nn.Parameter(t.randn(width)*.2)
        self.head=nn.Sequential(nn.Linear(width,48),nn.GELU(),nn.Linear(48,D))
    def forward(self,a,h=None):
        if self.kind=='gru':z,_=self.gru(F.one_hot(a,A).float(),h)
        else:
            # Learned diagonal multiplicative recurrence, no target state labels.
            # Native hidden coordinates mixed for observation by an invertible basis.
            start=self.init.expand(len(a),-1) if h is None else h.squeeze(0)
            gates=self.gate(a);g=t.tanh(gates)*2
            # normalized magnitude to prevent gradient blowup over long sequences
            g=g/(g.abs().detach().clamp_min(.05))
            z=g.cumprod(1)*start[:,None,:]
        return self.head(z),z

def train(family,seed,steps,kind):
    t.manual_seed(seed);g=t.Generator().manual_seed(seed+900);m=Teacher(kind=kind);o=t.optim.AdamW(m.parameters(),lr=.003);start=time.time(); rows=[]
    for i in range(1,steps+1):
        L=[8,16,24][int(t.randint(3,(),generator=g))];a,q,s,y=panel(family,128,L,g);p,h=m(a);loss=F.binary_cross_entropy_with_logits(p.gather(-1,q.unsqueeze(-1)).squeeze(-1),y.float());o.zero_grad();loss.backward();t.nn.utils.clip_grad_norm_(m.parameters(),1);o.step()
        if i in {250,500,1000,1500,2000,steps}:
            with t.no_grad():
                acc={}
                for l in [16,48]:
                    aa,qq,ss,yy=panel(family,512,l,t.Generator().manual_seed(12345+l)); pp,_=m(aa); acc[str(l)]=float(((pp>0)==ss).float().mean());acc[str(l)+'_exact']=float(((pp>0)==ss).all(-1).all(-1).float().mean())
            row={'step':i,'loss':float(loss.detach()),**acc};rows.append(row);print(kind,family,seed,row,flush=True)
            if acc['48']>=.999:break
    t.save(m.state_dict(),ROOT/f'{kind}-{family}-{seed}.pt');return {'kind':kind,'family':family,'seed':seed,'seconds':time.time()-start,'curve':rows}
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--steps',type=int,default=1500);ap.add_argument('--families',type=int,nargs='+',default=[0,1,2]);ap.add_argument('--seeds',type=int,nargs='+',default=[0,1,2]);ap.add_argument('--kind',choices=['gru','multiplicative'],default='gru');a=ap.parse_args();t.set_num_threads(2);rows=[]
    for f in a.families:
        for s in a.seeds:
            rows.append(train(f,s,a.steps,a.kind));(ROOT/f'{a.kind}_teachers.json').write_text(json.dumps(rows,indent=2))
