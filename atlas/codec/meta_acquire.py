"""Acquisition-trained ridge features on real census banks; CPU/CUDA.
Run audit before training. Held teacher family and target are explicit.
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
try:
    from atlas.codec.acquisition_bank import load_base, logit_features
except ImportError:
    from acquisition_bank import load_base, logit_features

TARGETS = ['hops', 'wdist', 'lognsp', 'reach']
LAM = [.001, .01, .1, 1., 10.]


def counts_from_dist(adj, dist, s, mask):
    # Edges directed source -> destination; invalid/unreachable distances -1.
    out = np.zeros_like(dist, dtype=np.float64)
    for b in range(len(dist)):
        root = int(np.argmax(s[b]))
        if not mask[b, root]:
            continue
        out[b, root] = 1
        for v in np.argsort(dist[b], kind='stable'):
            if v == root or not mask[b,v] or dist[b,v] <= 0:
                continue
            parents = (adj[b,:,v] > 0) & mask[b] & (dist[b] == dist[b,v]-1)
            out[b,v] = out[b,parents].sum()
    return np.log1p(out)


def hidden_gram(nodes):
    # [B,L,3,D,N] -> [B,N,3L,3L], invariant to common orthogonal channel change.
    z = nodes.astype(np.float32).transpose(0,4,1,2,3)
    if not np.isfinite(z).all():
        raise ValueError('nonfinite hidden state; reextract float32 or audit')
    z = z.reshape(z.shape[0],z.shape[1],-1,z.shape[-1])
    g = z @ z.swapaxes(-1,-2) / z.shape[-1]
    i,j = np.triu_indices(g.shape[-1])
    return np.sign(g[...,i,j])*np.log1p(np.abs(g[...,i,j]))


def load(path, device, mode):
    splits={}
    with np.load(path, allow_pickle=False) as f:
        meta=json.loads(str(f['meta'].item()))
        for split in ['support','query']:
            x,p,m,y=load_base(f,split)
            g=lambda k:f[split+'/'+k]
            recurrence=counts_from_dist(g('adj'),p[...,1],g('s1'),m)
            oracle=counts_from_dist(g('adj'),y[...,0],g('s1'),m)
            base=np.concatenate([x,p,recurrence[...,None]],-1)
            logits=g('logits')
            blocks=[base,logit_features(logits[:,-1:])]
            if mode in ('early','both'): blocks.append(logit_features(logits[:,:-1]))
            if mode in ('hidden','both'): blocks.append(hidden_gram(g('nodes')))
            z=np.concatenate(blocks,-1)
            T=lambda a:torch.as_tensor(a,device=device,dtype=torch.float32)
            splits[split]=(T(z),T(y),torch.as_tensor(m,device=device,dtype=torch.bool))
            score=lambda v:float(np.sum((v[m]-y[...,2][m])**2)/max(np.sum(y[...,2][m]**2),1e-12))
            meta.setdefault('count_audit',{})[split]={'predecessor_nmse':score(recurrence),'true_hops_nmse':score(oracle),
                                     'pred_hops_exact':float(np.mean(p[...,1][m]==y[...,0][m]))}
    return meta,splits


def standardize(xs,xq):
    mu=xs.mean(0); scale=(xs-mu).square().mean(0).sqrt().clamp_min(.01)
    return ((xs-mu)/scale).clamp(-20,20),((xq-mu)/scale).clamp(-20,20)


class Features(nn.Module):
    def __init__(self,d,width):
        super().__init__(); self.net=nn.Sequential(nn.Linear(d,width),nn.GELU(),nn.Linear(width,width))
    def forward(self,x):
        return torch.cat([x/x.shape[-1]**.5,self.net(x)/self.net[-1].out_features**.5],-1)


def solve(x,y,q,lam):
    # primal ridge; intercept via centering, fit on support nodes only.
    xm=x.mean(0); ym=y.mean(0); x=x-xm
    return (q-xm) @ torch.linalg.solve(x.T@x+lam*torch.eye(x.shape[-1],device=x.device),x.T@(y-ym))+ym


def episode(data, ids, qdata, qids, target, model=None, lam=.1):
    x,y,m=data; q,v,w=qdata
    X=x[ids][m[ids]]; Y=y[ids][...,target][m[ids]]
    Q=q[qids][w[qids]]; V=v[qids][...,target][w[qids]]
    X,Q=standardize(X,Q)
    if model is not None: X,Q=model(X),model(Q)
    else: X,Q=X/X.shape[-1]**.5,Q/Q.shape[-1]**.5
    return solve(X,Y,Q,lam),V


def nmse(p,v): return (p-v).square().sum()/v.square().sum().clamp_min(1e-8)


def select_lam(data,ids,target,model):
    # Group CV on target support; never access locked query targets.
    loss=[]
    for l in LAM:
        e=0.
        for held in np.array_split(ids,min(3,len(ids))):
            tr=np.setdiff1d(ids,held)
            p,v=episode(data,tr,data,held,target,model,l)
            e+=float((p-v).square().sum())
        loss.append(e)
    return LAM[int(np.argmin(loss))]


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('banks',nargs='+',type=Path)
    p.add_argument('--out',type=Path,required=True); p.add_argument('--device',default='cuda')
    p.add_argument('--holdout-family',default='bfs'); p.add_argument('--holdout-target',choices=TARGETS,default='lognsp')
    p.add_argument('--mode',choices=['final','early','hidden','both'],default='early')
    p.add_argument('--steps',type=int,default=300); p.add_argument('--width',type=int,default=64)
    p.add_argument('--seed',type=int,default=0); p.add_argument('--budgets',nargs='+',type=int,default=[4,8,16,32,64])
    p.add_argument('--audit-only',action='store_true'); p.add_argument('--force',action='store_true')
    p.add_argument('--same-target',action='store_true',help='allow source labels of held target (not novel-target acquisition)')
    a=p.parse_args(); rng=np.random.default_rng(a.seed); torch.manual_seed(a.seed)
    if a.out.exists(): p.error('output exists')
    if min(a.budgets)<2 or a.steps<1: p.error('invalid budgets or steps')
    device='cpu' if a.audit_only else a.device
    banks=[load(b,device,a.mode) for b in a.banks]
    held=[(m,d) for m,d in banks if m['task']==a.holdout_family]; train=[(m,d) for m,d in banks if m['task']!=a.holdout_family]
    result={'args':vars(a)|{'banks':[str(b) for b in a.banks],'out':str(a.out)},'audit':[m for m,d in banks],'rows':[],'train_loss':[]}
    a.out.parent.mkdir(parents=True,exist_ok=True)
    def save():
        tmp=a.out.with_suffix('.tmp'); tmp.write_text(json.dumps(result,indent=2,allow_nan=False)); tmp.replace(a.out)
    save()
    if a.audit_only: return
    if not held or not train: p.error('need distinct source and held-out teacher families')
    if a.holdout_target=='lognsp' and all(m['count_audit']['support']['predecessor_nmse']<.001 for m,d in held) and not a.force:
        result['stop']='predecessor recurrence solves held task; no GPU training justified'; save(); return
    target=TARGETS.index(a.holdout_target); tasks=list(range(len(TARGETS))) if a.same_target else [j for j in range(len(TARGETS)) if j!=target]
    if any(len(d['support'][0])<32 for m,d in train): p.error('need 32 source support graphs')
    if any(max(a.budgets)>len(d['support'][0]) for m,d in held): p.error('budget exceeds support')
    D=train[0][1]['support'][0].shape[-1]; model=Features(D,a.width).to(device); random=Features(D,a.width).to(device); random.load_state_dict(model.state_dict())
    if any(d['support'][0].shape[-1]!=D for m,d in banks): p.error('banks need common graph size and loop count')
    opt=torch.optim.AdamW(model.parameters(),lr=.001); start=time.perf_counter()
    for step in range(a.steps):
        m,data=train[int(rng.integers(len(train)))]; s=data['support']; n=int(rng.choice([4,8,16])); ids=rng.choice(len(s[0]),n+16,replace=False)
        j=int(rng.choice(tasks)); pred,y=episode(s,ids[:n],s,ids[n:],j,model,.1); loss=nmse(pred,y)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step()
        if step%25==0 or step+1==a.steps: result['train_loss'].append([step+1,float(loss.detach())]); save()
    if str(device).startswith('cuda'): torch.cuda.synchronize()
    result['seconds']=time.perf_counter()-start; result['parameters']=sum(p.numel() for p in model.parameters())
    torch.save(model.state_dict(),a.out.with_suffix('.pt'))
    with torch.no_grad():
        for m,data in held:
            s,q=data['support'],data['query']; order=rng.permutation(len(s[0])); qids=np.arange(len(q[0]))
            for n in a.budgets:
                if n>len(order): p.error('budget exceeds support')
                ids=order[:n]
                for name,net in [('linear',None),('random',random),('trained',model)]:
                    l=select_lam(s,ids,target,net); pred,y=episode(s,ids,q,qids,target,net,l)
                    result['rows'].append({'net':m['net'],'graphs':n,'arm':name,'ridge':l,'nmse':float(nmse(pred,y))})
            save()


if __name__=='__main__': main()
