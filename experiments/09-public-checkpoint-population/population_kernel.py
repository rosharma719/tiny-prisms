"""Population-trained executable kernel contexts. Only support x/y at acquisition."""
import argparse, json, time
from pathlib import Path
import numpy as np
import torch
from torch import nn


def kernels(a,b):
    dot=a@b.T/a.shape[-1]; dist=(a.square().mean(-1)[:,None]+b.square().mean(-1)[None,:]-2*dot).clamp_min(0)
    return torch.stack((dot,dot.square(),dot.pow(3),*[torch.exp(-dist/s) for s in (.25,1.,4.)]))


def normalize(x,q):
    mu=x.mean(0); scale=(x-mu).square().mean().sqrt().clamp_min(1e-5)
    return (x-mu)/scale,(q-mu)/scale,mu,scale


class Prior(nn.Module):
    def __init__(self):
        super().__init__(); self.net=nn.Sequential(nn.Linear(7,32),nn.Tanh(),nn.Linear(32,7))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)
    def forward(self,K,y):
        G=y@y.T; G=G-G.mean(0)[None,:]-G.mean(1)[:,None]+G.mean()
        C=K-K.mean(1,keepdim=True)-K.mean(2,keepdim=True)+K.mean((1,2),keepdim=True)
        align=(C*G).sum((1,2))/(C.square().sum((1,2)).sqrt()*G.square().sum().sqrt()).clamp_min(1e-8)
        z=self.net(torch.cat((align,align.new_tensor([np.log2(len(y))/8]))))
        return z[:6].softmax(0), .001+torch.exp(z[6].clamp(-8,4))*.1


class GlobalPrior(nn.Module):
    def __init__(self):
        super().__init__(); self.z=nn.Parameter(torch.zeros(7))
    def forward(self,K,y):
        return self.z[:6].softmax(0), .001+torch.exp(self.z[6].clamp(-8,4))*.1


def context(x,y,prior=None,weights=None,lam=.1):
    a,_,mu,scale=normalize(x,x); K=kernels(a,a); ym=y.mean(0)
    if prior is not None: weights,lam=prior(K,y-ym)
    alpha=torch.linalg.solve((weights[:,None,None]*K).sum(0)+lam*torch.eye(len(x),device=x.device),y-ym)
    return dict(a=a,mu=mu,scale=scale,ym=ym,alpha=alpha,weights=weights)


def execute(c,q):
    K=kernels((q-c['mu'])/c['scale'],c['a']); return (c['weights'][:,None,None]*K).sum(0)@c['alpha']+c['ym']


def choose(x,y):
    # Three group folds, centering refitted per fold (one token per doc).
    I=torch.eye(6,device=x.device); weights=torch.cat((I,torch.ones_like(I[:1])/6),0)
    best=None
    for w in weights:
        for lam in (.001,.01,.1,1.):
            loss=0.
            for va in np.array_split(np.arange(len(x)),min(3,len(x))):
                tr=np.setdiff1d(np.arange(len(x)),va); c=context(x[tr],y[tr],weights=w,lam=lam)
                loss+=float((execute(c,x[va])-y[va]).square().sum())
            if best is None or loss<best[0]: best=loss,w,lam
    return context(x,y,weights=best[1],lam=best[2])


def sample(bank,n,rng):
    x,y,doc=bank; ids=rng.choice(np.unique(doc),n,replace=False)
    ix=[rng.choice(np.flatnonzero(doc==j)) for j in ids]
    return x[ix],y[ix]


def train(banks,steps,seed,budgets,shuffle=False,global_only=False):
    torch.manual_seed(seed); rng=np.random.default_rng(seed); prior=(GlobalPrior() if global_only else Prior()).to(banks[0][0].device); shuffle_rng=np.random.default_rng(seed+1001); opt=torch.optim.Adam(prior.parameters(),lr=.003)
    for _ in range(steps):
        b=banks[int(rng.integers(len(banks)))]; n=int(rng.choice(budgets)); x,y=sample(b,n+16,rng)
        if shuffle: y=y[torch.as_tensor(shuffle_rng.permutation(len(y)),device=y.device)]
        c=context(x[:n],y[:n],prior); v=y[n:]; p=execute(c,x[n:]); loss=(p-v).square().sum()/v.square().sum().clamp_min(1e-8)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(prior.parameters(),1.); opt.step()
    return prior.eval()


def evaluate(banks,prior,shuffled,global_prior,budgets,seed):
    rng=np.random.default_rng(seed); rows=[]
    with torch.no_grad():
        for name,role,lineage,s,q in banks:
            if role!='test':continue
            x,y=sample(s,max(budgets),rng); v=q[1]
            for n in budgets:
                contexts={'generic_cv':choose(x[:n],y[:n]),'untrained':context(x[:n],y[:n],Prior().to(x.device)), 'population':context(x[:n],y[:n],prior),'global_population':context(x[:n],y[:n],global_prior),'shuffled_population':context(x[:n],y[:n],shuffled)}
                for arm,c in contexts.items():
                    p=execute(c,q[0]); rows.append(dict(name=name,lineage=lineage,n=n,arm=arm,nmse=float((p-v).square().sum()/v.square().sum().clamp_min(1e-8)),words=sum(t.numel() for t in c.values())))
    return rows


def fit(banks,budgets,steps,seed):
    source=[s for _,role,_,s,_ in banks if role=='train']; test=[s for _,role,_,s,_ in banks if role=='test']
    if not source or not test:raise ValueError('need training and held-out banks')
    if {l for _,r,l,*_ in banks if r=='train'} & {l for _,r,l,*_ in banks if r=='test'}:raise ValueError('lineage leakage')
    if any(len(np.unique(s[2]))<max(budgets)+16 for s in source) or any(len(np.unique(s[2]))<max(budgets) for s in test):raise ValueError('insufficient documents for budget')
    start=time.perf_counter(); prior=train(source,steps,seed,budgets); shuffled=train(source,steps,seed,budgets,True)
    global_prior=train(source,steps,seed,budgets,global_only=True)
    rows=[]
    for s in [seed,seed+1,seed+2]:
        rows.extend(dict(r,support_seed=s) for r in evaluate(banks,prior,shuffled,global_prior,budgets,s))
    return dict(rows=rows,seconds=time.perf_counter()-start,prior_parameters=sum(p.numel() for p in prior.parameters())),prior,shuffled,global_prior


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('banks',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--device',default='cuda');p.add_argument('--steps',type=int,default=1000);p.add_argument('--seed',type=int,default=0);p.add_argument('--budgets',type=int,nargs='+',default=[4,16,64,128]);a=p.parse_args()
    if a.out.exists() or min(a.budgets)<2 or a.steps<1:p.error('invalid budget or output exists')
    banks=[]
    for path in a.banks:
        with np.load(path,allow_pickle=False) as f:
            meta=json.loads(str(f['meta'].item())); splits=[(torch.tensor(f[s+'/x'],device=a.device,dtype=torch.float32),torch.tensor(f[s+'/y'],device=a.device,dtype=torch.float32),f[s+'/doc']) for s in ('support','query')]; banks.append((meta['name'],meta['role'],meta['lineage'],*splits))
    result,prior,shuffled,global_prior=fit(banks,a.budgets,a.steps,a.seed); a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(result,indent=2,allow_nan=False));torch.save({'prior':prior.state_dict(),'shuffled':shuffled.state_dict(),'global':global_prior.state_dict()},a.out.with_suffix('.pt'))

if __name__=='__main__':main()
