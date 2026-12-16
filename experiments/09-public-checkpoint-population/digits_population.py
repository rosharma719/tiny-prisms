import json,torch,numpy as np
from torch import nn
from sklearn.datasets import load_digits
from population_kernel import fit
torch.set_num_threads(1)
X,y=load_digits(return_X_y=True); X=torch.tensor(X/16,dtype=torch.float32); y=torch.tensor(y)
rng=np.random.default_rng(31); ids=rng.permutation(len(X)); tr,sp,q=np.split(ids,[1100,1450]);banks=[]; qual=[]
for seed in range(12):
    torch.manual_seed(seed); held=seed>=8; act=nn.ReLU if held else nn.GELU
    body=nn.Sequential(nn.Linear(64,16),act()); target=nn.Sequential(nn.Linear(16,32),act(),nn.Linear(32,16)) if held else nn.Sequential(nn.Linear(16,16),act()); head=nn.Linear(16,10); net=nn.Sequential(body,target,head); opt=torch.optim.Adam(net.parameters(),lr=.003)
    for epoch in range(35):
        for batch in np.array_split(rng.permutation(tr),15):
            loss=nn.functional.cross_entropy(net(X[batch]),y[batch]);opt.zero_grad();loss.backward();opt.step()
    with torch.no_grad():
        qual.append(dict(seed=seed,role='test' if held else 'train',accuracy=float((net(X[q]).argmax(1)==y[q]).float().mean())))
        def bank(ix):
            a=body(X[ix]);return a,target(a),np.arange(len(ix))
        banks.append((str(seed),'test' if held else 'train',str(seed),bank(sp),bank(q)))
result,_,_,_=fit(banks,[4,16,64],300,0); result['qualification']=qual
print(json.dumps(result,indent=2))
