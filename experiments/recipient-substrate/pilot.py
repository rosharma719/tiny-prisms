import torch, json
from torch import nn
torch.set_num_threads(2)
# Synthetic teacher: recurrent relational count and strongest witness, in fixed coordinates.
def sample(n,b,g,edit=False):
 x=torch.rand(b,n,n,generator=g); x=(x>.7).float(); s=torch.rand(b,n,n,generator=g)
 if edit: s[:,0]=torch.rand(b,n,generator=g)*2-0.5
 return x,s

def teacher(x,s):
 v=x[:,:,:,None]*s[:,None,:,:]; return .4*s+.3*v.sum(2)/4+.3*v.amax(2)
class Net(nn.Module):
 def __init__(self,hybrid):
  super().__init__(); self.hybrid=hybrid; self.msg=nn.Sequential(nn.Linear(2,16),nn.Tanh(),nn.Linear(16,8)); self.score=nn.Linear(8,1); self.out=nn.Sequential(nn.Linear(17,24),nn.Tanh(),nn.Linear(24,1))
 def forward(self,x,s):
  b,n,_=x.shape; a=x[:,:,:,None].expand(b,n,n,n); c=s[:,None,:,:].expand_as(a); v=self.msg(torch.stack((a,c),-1)); w=self.score(v).softmax(2); avg=(w*v).sum(2); extra=v.sum(2)/4 if self.hybrid else v.amax(2); return self.out(torch.cat((s[...,None],avg,extra),-1)).squeeze(-1)
results=[]
for seed in range(2):
 for hybrid in (False,True):
  torch.manual_seed(seed); g=torch.Generator().manual_seed(seed); m=Net(hybrid); opt=torch.optim.Adam(m.parameters(),lr=.003)
  for i in range(350):
   x,s=sample(8,16,g); y=teacher(x,s); loss=(m(x,s)-y).square().mean(); opt.zero_grad(); loss.backward(); opt.step()
  r={'seed':seed,'hybrid':hybrid}
  with torch.no_grad():
   for n in (8,16,32):
    for edit in (False,True):
     x,s=sample(n,16,torch.Generator().manual_seed(999),edit); t=s; p=s
     for _ in range(3): t=teacher(x,t); p=m(x,p)
     r[f'{n}_{edit}']=round((p-t).square().mean().item(),6)
  results.append(r); print(r,flush=True)
open('/mnt/data/pilot_results.json','w').write(json.dumps(results,indent=2))
