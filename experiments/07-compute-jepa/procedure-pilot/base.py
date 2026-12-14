import torch as t, torch.nn as nn, torch.nn.functional as F, itertools, json, time, argparse
from pathlib import Path
t.set_num_threads(2); t.set_flush_denormal(True)
V=7; P=8; D=32
def execute(x,r):
 y=x.clone()
 for i in range(P):
  m=r==i; z=x[m]
  if i==0:w=(z+1)%V
  elif i==1:w=(z*2)%V
  elif i==2:w=(z*z)%V
  elif i==3:w=z.flip(-1)
  elif i==4:w=z.roll(1,-1)
  elif i==5:w=z.cummax(-1).values
  elif i==6:w=t.maximum(z,z.roll(1,-1))
  else:w=(z+z.roll(1,-1))%V
  y[m]=w
 return y
g=t.Generator().manual_seed(712); probes=t.randint(V,(2048,6),generator=g)
allpairs=list(itertools.permutations(range(P),2)); heldgroups={(0,5),(1,6),(2,3),(4,7),(3,6),(2,7)}
def f(p):
 z=probes
 for i in p:z=execute(z,t.full((len(z),),i))
 return z.numpy().tobytes()
held=[p for p in allpairs if tuple(sorted(p)) in heldgroups]; fps={f(p) for p in held}; train=[p for p in allpairs if tuple(sorted(p)) not in heldgroups and f(p) not in fps]
assert all(any(p[j]==i for p in train) for i in range(P) for j in [0,1]);assert not {f(p) for p in train}&fps
trainfp={f(p) for p in train}; all3=[p for p in itertools.product(range(P),repeat=3) if p[:2] in held and p[1]!=p[2] and f(p) not in trainfp];all4=[p for p in itertools.product(range(P),repeat=4) if p[:2] in held and p[1]!=p[2] and p[2]!=p[3] and f(p) not in trainfp]
class Block(nn.Module):
 def __init__(self):
  super().__init__();self.qkv=nn.Linear(D,3*D);self.pos=nn.Linear(5,4);self.ff=nn.Sequential(nn.Linear(2*D,2*D),nn.GELU(),nn.Linear(2*D,D));self.norm=nn.LayerNorm(D)
 def forward(self,h):
  b,n,d=h.shape;i=t.arange(n,device=h.device);a=i[:,None];c=i[None,:];rel=t.stack([(a-c).float()/max(n-1,1),(a==c).float(),(c==(a-1)%n).float(),(c==n-1-a).float(),(c<=a).float()],-1);q,k,v=self.qkv(h).reshape(b,n,3,4,D//4).permute(2,0,3,1,4);att=(q@k.transpose(-1,-2))/(D//4)**.5+self.pos(rel).permute(2,0,1);u=(att.softmax(-1)@v).transpose(1,2).reshape(b,n,d);return self.norm(h+self.ff(t.cat([h,u],-1)))
class Executor(nn.Module):
 def __init__(self,mode):
  super().__init__();self.mode=mode;self.inp=nn.Linear(V,D);self.rules=nn.Embedding(P,D);self.block=Block();self.head=nn.Linear(D,V);self.adapters=nn.Parameter(t.zeros(P,D,D//4)) if mode=='bank' else None;self.up=nn.Parameter(t.randn(P,D//4,D)*.05) if mode=='bank' else None
 def step(self,x,r):
  h=self.inp(x)+self.rules(r)[:,None];h=self.block(h)
  if self.mode=='bank':h=h+(h@self.adapters[r])@self.up[r]
  return self.head(h)
 def forward(self,x,p):
  z=F.one_hot(x,V).float();ys=[]
  for k in range(p.shape[1]):l=self.step(z,p[:,k]);ys.append(l);z=l.softmax(-1)
  return ys
class Mono(nn.Module):
 def __init__(self):
  super().__init__();self.inp=nn.Linear(V,D);self.rules=nn.Embedding(P,D);self.pos=nn.Embedding(4,D);self.blocks=nn.ModuleList([Block(),Block()]);self.head=nn.Linear(D,V)
 def forward(self,x,p):
  h=self.inp(F.one_hot(x,V).float())+(self.rules(p)*(1+self.pos(t.arange(p.shape[1])))).sum(1)[:,None]
  for b in self.blocks:h=b(h)
  return [self.head(h)]
def batch(pairs,b,n,g):
 p=t.tensor(pairs)[t.randint(len(pairs),(b,),generator=g)];x=t.randint(V,(b,n),generator=g);z=x;ys=[]
 for i in range(p.shape[1]):z=execute(z,p[:,i]);ys.append(z)
 return x,p,ys
def ce(l,y):return F.cross_entropy(l.flatten(0,1),y.flatten())
@t.no_grad()
def ev(m,pairs,n,seed):
 g=t.Generator().manual_seed(seed);x,p,ys=batch(pairs,512,n,g);out=m(x,p);q=out[-1].argmax(-1);return {'token':(q==ys[-1]).float().mean().item(),'exact':(q==ys[-1]).all(-1).float().mean().item(),'steps':[float((l.argmax(-1)==y).all(-1).float().mean()) for l,y in zip(out,ys)] if len(out)==len(ys) else []}
def run(seed,arm,steps):
 t.manual_seed(seed);g=t.Generator().manual_seed(seed+1000);m=Mono() if arm=='mono_output' else Executor('bank' if arm=='bank_primitives' else 'shared');o=t.optim.AdamW(m.parameters(),lr=.003);start=time.time();curve=[]
 for s in range(1,steps+1):
  x,p,ys=batch(train,64,6,g)
  if arm in ('primitives','bank_primitives'):
   l0=m.step(F.one_hot(x,V).float(),p[:,0]);l1=m.step(F.one_hot(ys[0],V).float(),p[:,1]);loss=(ce(l0,ys[0])+ce(l1,ys[1]))/2
  else:
   l=m(x,p);loss=ce(l[-1],ys[-1]);
   if arm=='traces':loss=(ce(l[0],ys[0])+loss)/2
  o.zero_grad();loss.backward();t.nn.utils.clip_grad_norm_(m.parameters(),1);o.step()
  if s in (100,300,600,steps):
   row={'step':s,'seen':ev(m,train,6,900),'held':ev(m,held,6,901),'depth3':ev(m,all3,6,902),'depth4':ev(m,all4,6,903),'size12':ev(m,held,12,904)};curve.append(row);print(seed,arm,s,round(loss.item(),3),{k:round(v['exact'],3) for k,v in row.items() if k!='step'},flush=True)
 return {'seed':seed,'arm':arm,'parameters':sum(p.numel() for p in m.parameters()),'seconds':time.time()-start,'curve':curve}
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--steps',type=int,default=600);a.add_argument('--seeds',type=int,nargs='+',default=[1,2,3]);a.add_argument('--arms',nargs='+',default=['mono_output','shared_output','traces','primitives','bank_primitives']);a=a.parse_args();out=Path(__file__).parent/'results.json';rows=[];print('split',len(train),len(held),len(all3),len(all4),flush=True)
 for seed in a.seeds:
  for arm in a.arms:
   rows.append(run(seed,arm,a.steps));out.write_text(json.dumps({'train':train,'held':held,'depth3_count':len(all3),'depth4_count':len(all4),'config':vars(a),'rows':rows},indent=2))
