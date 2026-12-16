import torch,json
from torch import nn
torch.set_num_threads(2)
# Independently trained donors implement affine recurrent scalar dynamics, with different hidden bases.
# Extract from transitions, compare learned compiler to direct regression and shuffled evidence.
G=torch.Generator().manual_seed(123)
params=torch.rand(80,2,generator=G)*1.4-.7
D=[]
for a,b in params:
 m=nn.Sequential(nn.Linear(1,8),nn.Tanh(),nn.Linear(8,1)); o=torch.optim.Adam(m.parameters(),lr=.02)
 for _ in range(160):
  x=torch.rand(32,1,generator=G)*2-1; y=a*x+b; l=(m(x)-y).square().mean(); o.zero_grad(); l.backward(); o.step()
 D.append(m.eval())
x=torch.linspace(-1,1,8).view(-1,1)
with torch.no_grad(): Y=torch.stack([m(x).flatten() for m in D]); Q=torch.linspace(-1.5,1.5,41).view(-1,1); T=torch.stack([m(Q).flatten() for m in D])
# A transition encoder predicts a two-number executable code. No parameter labels used.
enc=nn.Sequential(nn.Linear(8,32),nn.Tanh(),nn.Linear(32,2)); opt=torch.optim.Adam(enc.parameters(),lr=.01)
for _ in range(500):
 c=enc(Y[:64]); pred=c[:,:1]*x.T+c[:,1:]; loss=(pred-Y[:64]).square().mean(); opt.zero_grad(); loss.backward(); opt.step()
with torch.no_grad():
 c=enc(Y[64:]); fit=Y[64:]@torch.linalg.pinv(torch.cat((x,torch.ones_like(x)),1)).T
 def mse(c):return float((c[:,:1]*Q.T+c[:,1:]-T[64:]).square().mean())
 r={'learned_compiler':mse(c),'least_squares':mse(fit),'shuffled_donor':mse(c.roll(1,0)),'zero':float(T[64:].square().mean())}; print(r);open('/mnt/data/compiler_results.json','w').write(json.dumps(r,indent=2))
