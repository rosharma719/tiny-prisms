"""Document-split variable-projection capacity gate; does not train a population prior."""
import argparse, copy, json, math, time
from pathlib import Path
import torch
from torch import nn


def phi(x, w, b):
    return torch.cat((torch.ones_like(x[:, :1]), x, torch.tanh(x @ w + b)), 1)


def ridge(a, y, lam):
    return torch.linalg.solve(a.T @ a + lam * torch.eye(a.shape[1], device=a.device, dtype=a.dtype), a.T @ y)


def nmse(p, y):
    return float((p-y).square().sum() / y.square().sum().clamp_min(1e-12))


def predictor(context, x):
    shape = x.shape
    x = x.reshape(-1, shape[-1]).float() / context['scale']
    z = phi(x, context['w'], context['b']) @ context['c']
    return z.reshape(*shape[:-1], z.shape[-1])


def capacity(x, y, doc, q, v, ranks=(8, 32), steps=100, seed=0, lr=.001, every=10):
    """Fit/validation are split by document, refit final readouts on all support.
    Full-support ridge at each feature update; detached exact optimum gives the
    variable-projection gradient for the regularized training objective.
    """
    torch.manual_seed(seed)
    groups = torch.unique(doc).sort().values
    if len(groups) < 4:
        raise ValueError('need at least four distinct support documents')
    hold = groups[torch.randperm(len(groups), generator=torch.Generator().manual_seed(seed))[:max(1,len(groups)//4)].to(groups.device)]
    val = torch.isin(doc, hold); train = ~val
    scale = x[train].square().mean().sqrt().clamp_min(1e-6)
    a, b, ya, yb = x[train]/scale, x[val]/scale, y[train], y[val]
    rows, contexts = [], {}
    for r in (0, *ranks):
        w0 = torch.randn(x.shape[-1], r, generator=torch.Generator().manual_seed(seed+r)).to(x.device)/x.shape[-1]**.5
        b0 = torch.zeros(r, device=x.device)
        fa, fb = phi(a,w0,b0), phi(b,w0,b0)
        lam = min((.01,.1,1.,10.), key=lambda l: nmse(fb @ ridge(fa,ya,l),yb))
        def finish(arm, w, bias, score, elapsed, selected_step):
            c = ridge(phi(x/scale,w,bias), y, lam)
            key = f'{arm}-{r}'
            context = dict(w=w.detach().clone(), b=bias.detach().clone(), c=c.detach(), scale=scale.detach())
            contexts[key] = context
            words = c.numel()+1+(w.numel()+bias.numel() if arm=='varpro' else 0)
            rows.append(dict(key=key, arm=arm, rank=r, ridge=lam, validation_nmse=score, nmse=nmse(predictor(context,q),v), words=words, fp32_bytes=4*words, serialized_tensor_words=sum(t.numel() for t in context.values()), selected_step=selected_step, seconds=elapsed))
        initial = nmse(fb @ ridge(fa,ya,lam), yb)
        with torch.no_grad():
            finish('linear' if r==0 else 'fixed',w0,b0,initial,0.,0)
        if not r:
            continue
        w, bias = nn.Parameter(w0.clone()), nn.Parameter(b0.clone())
        opt = torch.optim.Adam([w,bias],lr=lr)
        best = (initial,w0.clone(),b0.clone(),0)
        start = time.perf_counter()
        for t in range(1,steps+1):
            f = phi(a,w,bias)
            with torch.no_grad():
                c = ridge(f.detach(),ya,lam)
            loss = ((f@c-ya).square().sum()+lam*c.square().sum())/ya.numel()
            opt.zero_grad(); loss.backward(); opt.step()
            if t % every==0 or t==steps:
                with torch.no_grad():
                    score = nmse(phi(b,w,bias) @ ridge(phi(a,w,bias),ya,lam),yb)
                    if score < best[0]:
                        best = (score,w.detach().clone(),bias.detach().clone(),t)
        if x.is_cuda: torch.cuda.synchronize()
        with torch.no_grad(): finish('varpro',best[1],best[2],best[0],time.perf_counter()-start,best[3])
    return rows, contexts


def quantize(module,bits):
    """Symmetric per-stored-matrix-row round-to-nearest, dequantized for evaluation.
    Byte count is hypothetical packed codes + fp32 scales + fp32 untouched params.
    """
    result=copy.deepcopy(module); total=0; hi=2**(bits-1)-1
    with torch.no_grad():
        for p in result.parameters():
            if p.ndim==2:
                z=p.float(); scale=z.abs().amax(1,keepdim=True).clamp_min(1e-12)/hi
                p.copy_((z/scale).round().clamp(-hi,hi)*scale)
                total += math.ceil(p.numel()*bits/8)+4*p.shape[0]
            else: total += 4*p.numel()
    return result,total


def load_tokens(tok,docs,limit,device):
    out=[]
    for text in docs:
        x=tok(text,return_tensors='pt',truncation=True,max_length=limit)
        if x['input_ids'].numel(): out.append({k:v.to(device) for k,v in x.items()})
    return out


def collect(model,block,inputs):
    xs,ys,ds=[],[],[]
    def hook(_,args,out):
        x=args[0].detach().reshape(-1,args[0].shape[-1]).float(); y=out.detach().reshape(-1,out.shape[-1]).float()
        xs.append(x); ys.append(y); ds.append(torch.full((len(x),),len(ds),device=x.device,dtype=torch.long))
    h=block.register_forward_hook(hook)
    try:
        with torch.no_grad():
            for x in inputs: model(**x,use_cache=False)
    finally: h.remove()
    return torch.cat(xs),torch.cat(ys),torch.cat(ds)


class Substitute(nn.Module):
    def __init__(self, fn):
        super().__init__(); self.fn=fn
    def forward(self, x):
        return self.fn(x).to(x.dtype)


def nll(model,inputs,layer=None,replacement=None):
    total=0.; count=0
    original=layer.mlp if replacement is not None else None
    if replacement is not None: layer.mlp=Substitute(replacement).eval()
    try:
        with torch.no_grad():
            for x in inputs:
                ids=x['input_ids']; n=ids.numel()-1
                if n<1: continue
                logits=model(**x,use_cache=False).logits[:,:-1].float()
                total+=float(nn.functional.cross_entropy(logits.reshape(-1,logits.shape[-1]),ids[:,1:].reshape(-1),reduction='sum')); count+=n
    finally:
        if original is not None: layer.mlp=original
    return total/count if count else None


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',required=True); p.add_argument('--revision',required=True); p.add_argument('--docs',type=Path,required=True); p.add_argument('--out',type=Path,required=True)
    p.add_argument('--layers',type=int,nargs='+',default=[0]); p.add_argument('--device',default='cpu'); p.add_argument('--support-docs',type=int,default=64); p.add_argument('--query-docs',type=int,default=32); p.add_argument('--tokens',type=int,default=64); p.add_argument('--ranks',type=int,nargs='+',default=[8,32,64]); p.add_argument('--steps',type=int,default=100); p.add_argument('--seed',type=int,default=0); p.add_argument('--lr',type=float,default=.001); p.add_argument('--every',type=int,default=10); p.add_argument('--graft',action='store_true')
    a=p.parse_args()
    if a.out.exists(): p.error('output exists')
    if a.support_docs<4 or min(a.query_docs,a.tokens,a.steps,a.every,*a.ranks)<1 or a.lr<=0 or len(set(a.ranks))!=len(a.ranks): p.error('invalid sizes')
    from transformers import AutoModelForCausalLM,AutoTokenizer
    model=AutoModelForCausalLM.from_pretrained(a.model,revision=a.revision,trust_remote_code=False,use_safetensors=True).to(a.device).eval()
    tok=AutoTokenizer.from_pretrained(a.model,revision=a.revision,trust_remote_code=False)
    layers=model.gpt_neox.layers if hasattr(model,'gpt_neox') else model.transformer.h
    docs=list(dict.fromkeys(json.loads(l)['text'] for l in a.docs.read_text().splitlines() if l.strip()))
    if len(docs)<a.support_docs+a.query_docs: p.error('not enough documents')
    ix=torch.randperm(len(docs),generator=torch.Generator().manual_seed(a.seed)).tolist()
    s=load_tokens(tok,[docs[i] for i in ix[:a.support_docs]],a.tokens,a.device); t=load_tokens(tok,[docs[i] for i in ix[a.support_docs:a.support_docs+a.query_docs]],a.tokens,a.device)
    result={'args':vars(a)|{'docs':str(a.docs),'out':str(a.out)},'layers':[], 'native_nll':nll(model,t) if a.graft else None}
    a.out.parent.mkdir(parents=True,exist_ok=True)
    for i in a.layers:
        block=layers[i].mlp; x,y,d=collect(model,block,s); q,v,_=collect(model,block,t)
        rows,contexts=capacity(x,y,d,q,v,a.ranks,a.steps,a.seed,a.lr,a.every)
        for bits in (4,8):
            quant,storage=quantize(block,bits)
            with torch.no_grad(): row=dict(arm=f'native_rtn{bits}',nmse=nmse(quant(q.to(next(quant.parameters()).dtype)).float(),v),packed_bytes=storage)
            if a.graft: row['nll']=nll(model,t,layers[i],quant)
            rows.append(row)
        if a.graft:
            # Choose by support validation only, never by query NMSE.
            for arm in ('fixed','varpro','linear'):
                row=min((r for r in rows if r['arm']==arm),key=lambda r:r['validation_nmse'])
                ctx=contexts[row['key']]; row['nll']=nll(model,t,layers[i],lambda z:predictor(ctx,z))
        torch.save({k:{n:v.cpu() for n,v in c.items()} for k,c in contexts.items()},a.out.with_name(a.out.stem+f'-layer{i}.pt'))
        result['layers'].append(dict(layer=i,native_words=sum(p.numel() for p in block.parameters()),support_tokens=len(x),query_tokens=len(q),rows=rows))
        tmp=a.out.with_suffix('.tmp'); tmp.write_text(json.dumps(result,indent=2,allow_nan=False)); tmp.replace(a.out)
        print('layer',i,rows,flush=True)


if __name__=='__main__': main()
