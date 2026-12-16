"""Real-block capacity gate. JSONL documents: {"text": ...}. No remote code/pickle."""
import argparse, json, time
from pathlib import Path
import torch
from torch import nn


def fit(x,y,l):
    return torch.linalg.solve(x.T@x+l*torch.eye(x.shape[-1],device=x.device),x.T@y)


def features(x,w,b):
    return torch.cat((torch.ones_like(x[:,:1]),x,torch.tanh(x@w+b)),1)


def error(p,y):
    return float((p-y).square().sum()/y.square().sum().clamp_min(1e-12))


def capacity(x,y,q,v,ranks=(8,32),steps=100,seed=0):
    """Full calibration oracle, not a few-shot or population-learning claim."""
    torch.manual_seed(seed); d,o=x.shape[-1],y.shape[-1]
    # Scalar RMS normalization preserves the input geometry; charge scale as a word.
    scale=x.square().mean().sqrt().clamp_min(1e-6); x=x/scale; q=q/scale
    rows=[]
    for r in ranks:
        w=torch.randn(d,r,device=x.device)/d**.5; b=torch.zeros(r,device=x.device)
        # Fixed random map; seed defines shared features. Context is dense readout.
        a=features(x,w,b); c=fit(a,y,.01); pred=features(q,w,b)@c
        rows.append(dict(arm='fixed_features',rank=r,nmse=error(pred,v),words=c.numel()+1))
        # Learn features and readout independently; account for all stored parameters.
        w=nn.Parameter(w); b=nn.Parameter(b); c=nn.Parameter(c)
        opt=torch.optim.Adam([w,b,c],lr=.003); start=time.perf_counter()
        for _ in range(steps):
            ix=torch.randint(len(x),(min(256,len(x)),),device=x.device)
            loss=(features(x[ix],w,b)@c-y[ix]).square().mean()
            opt.zero_grad(); loss.backward(); opt.step()
        if x.is_cuda: torch.cuda.synchronize()
        with torch.no_grad():
            rows.append(dict(arm='adaptive_features',rank=r,nmse=error(features(q,w,b)@c,v),words=w.numel()+b.numel()+c.numel()+1,seconds=time.perf_counter()-start))
    with torch.no_grad():
        w=torch.empty(d,0,device=x.device); b=torch.empty(0,device=x.device)
        c=fit(features(x,w,b),y,.01)
        rows.append(dict(arm='linear',rank=0,nmse=error(features(q,w,b)@c,v),words=c.numel()+1))
    return rows


def collect(model_id,revision,docs,layer,device,limit):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    model=AutoModelForCausalLM.from_pretrained(model_id,revision=revision,trust_remote_code=False,use_safetensors=True).to(device).eval()
    tok=AutoTokenizer.from_pretrained(model_id,revision=revision,trust_remote_code=False)
    if hasattr(model,'gpt_neox'): block=model.gpt_neox.layers[layer].mlp
    elif hasattr(model,'transformer'): block=model.transformer.h[layer].mlp
    else: raise ValueError('unsupported MLP layout')
    xs,ys=[],[]
    def hook(_,args,out):
        if not isinstance(out,torch.Tensor): raise ValueError('non-tensor MLP output')
        xs.append(args[0].detach().reshape(-1,args[0].shape[-1]).float().cpu()); ys.append(out.detach().reshape(-1,out.shape[-1]).float().cpu())
    h=block.register_forward_hook(hook)
    try:
        with torch.no_grad():
            for text in docs:
                inp=tok(text,return_tensors='pt',truncation=True,max_length=limit)
                if inp['input_ids'].numel()==0: raise ValueError('empty document')
                model(**{k:v.to(device) for k,v in inp.items()},use_cache=False)
    finally: h.remove()
    return torch.cat(xs),torch.cat(ys),sum(p.numel() for p in block.parameters())


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--model',required=True);p.add_argument('--revision',required=True);p.add_argument('--docs',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--layer',type=int,default=0);p.add_argument('--device',default='cpu');p.add_argument('--support-docs',type=int,default=64);p.add_argument('--query-docs',type=int,default=32);p.add_argument('--tokens',type=int,default=64);p.add_argument('--ranks',type=int,nargs='+',default=[8,32,64]);p.add_argument('--steps',type=int,default=100);p.add_argument('--seed',type=int,default=0);a=p.parse_args()
    if a.out.exists(): p.error('output exists')
    if min(a.support_docs,a.query_docs,a.tokens,a.steps,*a.ranks)<1:p.error('positive sizes required')
    docs=list(dict.fromkeys(json.loads(line)['text'] for line in a.docs.read_text().splitlines() if line.strip()))
    if len(docs)<a.support_docs+a.query_docs:p.error('not enough unique documents')
    ix=torch.randperm(len(docs),generator=torch.Generator().manual_seed(a.seed)).tolist();s=[docs[i] for i in ix[:a.support_docs]];t=[docs[i] for i in ix[a.support_docs:a.support_docs+a.query_docs]]
    x,y,n=collect(a.model,a.revision,s,a.layer,a.device,a.tokens)
    q,v,_=collect(a.model,a.revision,t,a.layer,a.device,a.tokens)
    rows=capacity(x.to(a.device),y.to(a.device),q.to(a.device),v.to(a.device),a.ranks,a.steps,a.seed)
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(dict(args=vars(a)|{'docs':str(a.docs),'out':str(a.out)},native_words=n,support_tokens=len(x),query_tokens=len(q),rows=rows),indent=2,allow_nan=False))


if __name__=='__main__':main()
