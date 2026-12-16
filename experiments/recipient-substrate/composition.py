import torch,json
from torch import nn
torch.set_num_threads(2)
# Fit a shared nonlinear executor on independently trained donors, then compose held-out donors.
def run(seed):
 torch.manual_seed(seed)
 x=torch.linspace(-1,1,16); q=torch.linspace(-1,1,101)
 a=torch.randn(72,3)*.35
 donors=[]
 for c in a:
  m=nn.Sequential(nn.Linear(1,12),nn.Tanh(),nn.Linear(12,1)); opt=torch.optim.Adam(m.parameters(),lr=.02)
  for _ in range(100):
   t=torch.rand(64,1)*2-1; y=(c[0]*t+c[1]*t.sin()*2+c[2]*t.square()).tanh(); loss=(m(t)-y).square().mean();opt.zero_grad();loss.backward();opt.step()
  donors.append(m.eval())
 with torch.no_grad(): Y=torch.stack([m(x[:,None]).flatten() for m in donors])
 enc=nn.Sequential(nn.Linear(16,32),nn.Tanh(),nn.Linear(32,4)); dec=nn.Sequential(nn.Linear(5,32),nn.Tanh(),nn.Linear(32,1)); opt=torch.optim.Adam(list(enc.parameters())+list(dec.parameters()),lr=.005)
 def execute(c,t):return dec(torch.cat([c[:,None,:].expand(-1,t.shape[1],-1),t[:,:,None]],-1)).squeeze(-1)
 for _ in range(600):
  c=enc(Y[:56]); t=torch.rand(56,32)*2-1
  with torch.no_grad(): target=torch.stack([m(v[:,None]).flatten() for m,v in zip(donors,t)])
  loss=(execute(c,t)-target).square().mean();opt.zero_grad();loss.backward();opt.step()
 with torch.no_grad():
  c=enc(Y[56:]); t=q.expand(16,-1); y=Y[56:]; coeff=y@torch.linalg.pinv(torch.stack([x**i for i in range(4)],1)).T
  def poly(c,t):return sum(c[:,i,None]*t**i for i in range(4))
  target=torch.stack([m(v[:,None]).flatten() for m,v in zip(donors[56:],t)])
  target2=torch.stack([m(v[:,None]).flatten() for m,v in zip(donors[56:],target.roll(1,0))])
  p=execute(c,t); b=poly(coeff,t)
  mse=lambda a,b:float((a-b).square().mean())
  return dict(seed=seed, single=mse(p,target), polynomial_single=mse(b,target), composition=mse(execute(c,p.roll(1,0)),target2), polynomial_composition=mse(poly(coeff,b.roll(1,0)),target2), wrong_code=mse(execute(c.roll(2,0),p.roll(1,0)),target2))
if __name__=='__main__':
 r=[run(s) for s in range(3)]; print(json.dumps(r,indent=2))
