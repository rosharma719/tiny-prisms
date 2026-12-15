import torch,json
from torch import nn
torch.set_num_threads(2)
def run(seed):
 torch.manual_seed(seed)
 d=4; A=torch.randn(40,d,d)*.22; Q=torch.linalg.qr(torch.randn(40,3,d,d)).Q
 def sample(ids,view,b):
  x=torch.randn(len(ids),b,d); y=x@A[ids]; return x@Q[ids,view],y@Q[ids,view]
 enc=nn.Sequential(nn.Linear(64,128),nn.ReLU(),nn.Linear(128,16)); opt=torch.optim.Adam(enc.parameters(),lr=.002)
 ids=torch.arange(32)
 for i in range(1000):
  x,y=sample(ids,i%2,8); u,v=sample(ids,i%2,16); m=enc(torch.cat([x,y],-1).flatten(1)).reshape(-1,d,d); loss=(u@m-v).square().mean();opt.zero_grad();loss.backward();opt.step()
 with torch.no_grad():
  ids=torch.arange(32,40); x,y=sample(ids,2,8); u,v=sample(ids,2,128); m=enc(torch.cat([x,y],-1).flatten(1)).reshape(-1,d,d); ridge=torch.linalg.lstsq(x,y).solution
  u2,v2=sample(ids,0,128); align=Q[ids,0].transpose(-1,-2)@Q[ids,2]; mse=lambda a,b:float((a-b).square().mean())
  return dict(seed=seed,learned=mse(u@m,v),least_squares=mse(u@ridge,v),cross_view_unaligned=mse(u2@ridge,v2),cross_view_oracle=mse(u2@align@ridge@align.transpose(-1,-2),v2),zero=mse(torch.zeros_like(v),v))
if __name__=='__main__': print(json.dumps([run(s) for s in range(3)],indent=2))
