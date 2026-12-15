import torch,json
from torch import nn
torch.set_num_threads(2)
def run(seed):
 torch.manual_seed(seed)
 # Donors trained on independent inputs, with independently randomized hidden coordinates.
 Y=[]; K=[]
 for i in range(80):
  k=i%2; m=nn.Sequential(nn.Linear(2,12),nn.Tanh(),nn.Linear(12,1)); o=torch.optim.Adam(m.parameters(),lr=.02)
  for _ in range(100):
   x=torch.rand(64,2)*2-1; loss=(m(x).flatten()-x[:,k]).square().mean();o.zero_grad();loss.backward();o.step()
  with torch.no_grad():
   a=torch.linspace(-.7,.7,12); x=torch.stack([a,a],1); e=x.clone();e[:,1]+=.2
   h=m[:2](x); he=m[:2](e); p=m(x).flatten(); pe=m(e).flatten()
   Y.append([p,torch.cat([p,h.square().mean(1)]),torch.cat([p,pe-p,(he-h).square().mean(1)])]);K.append(k)
 k=torch.tensor(K); result={}
 for j,name in enumerate(['output','trace','intervention']):
  z=torch.stack([v[j] for v in Y]); model=nn.Sequential(nn.Linear(z.shape[1],32),nn.Tanh(),nn.Linear(32,2));o=torch.optim.Adam(model.parameters(),lr=.01)
  for _ in range(200):
   loss=nn.functional.cross_entropy(model(z[:60]),k[:60]);o.zero_grad();loss.backward();o.step()
  with torch.no_grad():
   pred=model(z[60:]).argmax(1);result[name]=int((pred==k[60:]).sum())
 return result
if __name__=='__main__':print(json.dumps([run(s) for s in range(3)],indent=2))

