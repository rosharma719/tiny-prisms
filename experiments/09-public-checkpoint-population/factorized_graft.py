"""Budgeted MLP graft: output-only fit versus downstream-aware QAT. No population prior."""
import argparse, copy, json, math, time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F


def quant(w, bits):
    if not bits:
        return w
    hi = 2**(bits-1)-1
    s = w.detach().abs().amax(1, keepdim=True).clamp_min(1e-8)/hi
    q = (w/s).round().clamp(-hi, hi)*s
    return w + (q-w).detach()


class Dense(nn.Linear):
    def __init__(self, i, o, bits, bias=True):
        super().__init__(i,o,bias=bias); self.bits=bits
    def forward(self,x):
        return F.linear(x,quant(self.weight,self.bits),self.bias)


class Context(nn.Module):
    def __init__(self,d,r,k,bits):
        super().__init__(); self.up=Dense(d,r,bits); self.down=Dense(r,d,bits)
        self.left=Dense(d,k,bits,False) if k else None
        self.right=Dense(k,d,bits,False) if k else None
    def forward(self,x):
        z=self.down(F.gelu(self.up(x.float())))
        return z if self.left is None else z+self.right(self.left(x.float()))


def bytes_used(module):
    total=0
    for sub in module.modules():
        if isinstance(sub,Dense):
            w=sub.weight
            total+=math.ceil(w.numel()*sub.bits/8)+4*w.shape[0] if sub.bits else 4*w.numel()
            if sub.bias is not None: total+=4*sub.bias.numel()
    return total


def native_qat(block,bits):
    """Replace nn.Linear only; Pythia MLP is supported, other layouts rejected."""
    q=copy.deepcopy(block).float()
    for name,m in list(q.named_children()):
        if isinstance(m,nn.Linear):
            layer=Dense(m.in_features,m.out_features,bits,m.bias is not None).to(m.weight.device)
            layer.load_state_dict(m.state_dict()); setattr(q,name,layer)
    if any(not isinstance(m,Dense) for m in q.modules() if isinstance(m,nn.Linear)) or sum(p.numel() for p in q.parameters())!=sum(p.numel() for m in q.modules() if isinstance(m,Dense) for p in m.parameters(recurse=False)):
        raise ValueError('unsupported native MLP layout')
    return q


def graft(model,layer,student,inp):
    old=layer.mlp; layer.mlp=student
    try: return model(**inp,use_cache=False).logits
    finally: layer.mlp=old


def loss_kl(logits,teacher):
    a=F.log_softmax(logits[:,:-1].float(),-1); b=F.log_softmax(teacher[:,:-1].float(),-1)
    return (b.exp()*(b-a)).sum(-1).mean()


def nll(logits,inp):
    return F.cross_entropy(logits[:,:-1].float().reshape(-1,logits.shape[-1]),inp['input_ids'][:,1:].reshape(-1))


def collect(model,layer,docs):
    data=[]; states=[]
    def hook(_,args,out): states.append((args[0].detach().float(),out.detach().float()))
    h=layer.mlp.register_forward_hook(hook)
    try:
        with torch.no_grad():
            for inp in docs:
                states.clear(); logits=model(**inp,use_cache=False).logits
                if len(states)!=1: raise ValueError('expected one MLP call')
                x,y=states[0]; data.append((inp,x,y))
    finally: h.remove()
    return data


def score(model,layer,student,data):
    count=0; kl=ce=se=norm=0.
    with torch.no_grad():
        for inp,x,y in data:
            teacher=model(**inp,use_cache=False).logits; pred=graft(model,layer,student,inp)
            n=inp['input_ids'].numel()-1
            kl+=float(loss_kl(pred,teacher))*n; ce+=float(nll(pred,inp))*n; count+=n
            se+=float((student(x)-y).square().sum()); norm+=float(y.square().sum())
    return dict(kl=kl/count,nll=ce/count,nmse=se/max(norm,1e-12),tokens=count)


def calibrate(model,layer,student,train,val,steps,objective,seed,lr,every):
    # All arms use the same document order. No query data are accessed here.
    opt=torch.optim.AdamW(student.parameters(),lr=lr); rng=torch.Generator().manual_seed(seed)
    initial=score(model,layer,student,val); key='nmse' if objective=='mse' else 'kl'
    best=initial[key]; state=copy.deepcopy(student.state_dict()); selected=0; curve=[dict(step=0,**initial)]
    start=time.perf_counter()
    for step in range(1,steps+1):
        inp,x,y=train[int(torch.randint(len(train),(1,),generator=rng))]
        if objective=='mse': loss=(student(x)-y).square().mean()/y.square().mean().clamp_min(1e-8)
        else:
            with torch.no_grad(): teacher=model(**inp,use_cache=False).logits
            loss=loss_kl(graft(model,layer,student,inp),teacher)
            if objective=='hybrid': loss=loss+.1*(student(x)-y).square().mean()/y.square().mean().clamp_min(1e-8)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(student.parameters(),1.); opt.step()
        if step%every==0 or step==steps:
            s=score(model,layer,student,val); curve.append(dict(step=step,**s))
            if s[key]<best: best=s[key]; state=copy.deepcopy(student.state_dict()); selected=step
    if next(student.parameters()).is_cuda: torch.cuda.synchronize()
    student.load_state_dict(state)
    return dict(curve=curve,selected_step=selected,seconds=time.perf_counter()-start)


def run_layer(model,layer,train,val,query,ranks,bits,k,steps,seed,lr,every,objectives,save):
    model.requires_grad_(False); model.eval()
    original=layer.mlp; rows=[]
    with torch.no_grad(): native=score(model,layer,original,query)
    # native white-box RTN and calibrated QAT are both stronger-information controls.
    for b in [4,8]:
        q=native_qat(original,b).requires_grad_(True); q.eval()
        rows.append(dict(arm=f'native_rtn{b}',bytes=bytes_used(q),**score(model,layer,q,query)))
        trace=calibrate(model,layer,q,train,val,steps,'kl',seed,lr,every)
        rows.append(dict(arm=f'native_qat{b}',bytes=bytes_used(q),**score(model,layer,q,query),**trace)); save(rows)
    for r in ranks:
        for b in bits:
            torch.manual_seed(seed+r)
            d=train[0][1].shape[-1]; init=Context(d,r,k,b).to(train[0][1].device)
            # Matched output-only warm start for every objective, selected on support.
            warm=calibrate(model,layer,init,train,val,steps,'mse',seed,lr,every)
            for obj in objectives:
                student=copy.deepcopy(init)
                trace=calibrate(model,layer,student,train,val,steps,obj,seed+1,lr,every)
                row=dict(arm=obj,rank=r,bits=b,skip_rank=k,bytes=bytes_used(student),**score(model,layer,student,query),warm=warm,**trace)
                rows.append(row); save(rows,student,f'{obj}-r{r}-b{b}')
    assert layer.mlp is original
    return dict(native=native,rows=rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',required=True); p.add_argument('--revision',required=True); p.add_argument('--docs',type=Path,required=True); p.add_argument('--out',type=Path,required=True)
    p.add_argument('--layers',nargs='+',type=int,default=[0,2,4]); p.add_argument('--device',default='cuda'); p.add_argument('--ranks',nargs='+',type=int,default=[64,128]); p.add_argument('--bits',nargs='+',type=int,choices=[0,4,8],default=[8]); p.add_argument('--skip-rank',type=int,default=8); p.add_argument('--steps',type=int,default=300); p.add_argument('--every',type=int,default=50); p.add_argument('--seed',type=int,default=0); p.add_argument('--lr',type=float,default=.001); p.add_argument('--support-docs',type=int,default=64); p.add_argument('--query-docs',type=int,default=32); p.add_argument('--tokens',type=int,default=64); p.add_argument('--objectives',nargs='+',choices=['mse','kl','hybrid'],default=['mse','kl','hybrid']); a=p.parse_args()
    if a.out.exists() or a.support_docs<4 or min(a.query_docs,a.steps,a.every,a.tokens,*a.ranks)<1 or a.skip_rank<0: p.error('invalid sizes or output exists')
    from transformers import AutoModelForCausalLM,AutoTokenizer
    model=AutoModelForCausalLM.from_pretrained(a.model,revision=a.revision,trust_remote_code=False,use_safetensors=True).float().to(a.device).eval(); tok=AutoTokenizer.from_pretrained(a.model,revision=a.revision,trust_remote_code=False)
    layers=model.gpt_neox.layers
    docs=list(dict.fromkeys(json.loads(l)['text'] for l in a.docs.read_text().splitlines() if l.strip()))
    if len(docs)<a.support_docs+a.query_docs: p.error('insufficient documents')
    ix=torch.randperm(len(docs),generator=torch.Generator().manual_seed(a.seed)).tolist()
    def tokens(indices):
        out=[]
        for i in indices:
            z=tok(docs[i],return_tensors='pt',truncation=True,max_length=a.tokens)
            if z['input_ids'].numel()>1: out.append({k:v.to(a.device) for k,v in z.items()})
        if not out: raise ValueError('empty split')
        return out
    nv=max(1,a.support_docs//4); train=tokens(ix[:a.support_docs-nv]); val=tokens(ix[a.support_docs-nv:a.support_docs]); query=tokens(ix[a.support_docs:a.support_docs+a.query_docs]); a.out.parent.mkdir(parents=True,exist_ok=True)
    result=dict(args=vars(a)|{'out':str(a.out),'docs':str(a.docs)},layers={})
    def persist():
        tmp=a.out.with_suffix('.tmp'); tmp.write_text(json.dumps(result,indent=2,allow_nan=False)); tmp.replace(a.out)
    for i in a.layers:
        layer=layers[i]; data=[collect(model,layer,z) for z in (train,val,query)]
        def save(rows,student=None,key=None):
            result['layers'][str(i)]={'rows':rows,'partial':True}; persist()
            if student is not None: torch.save(student.state_dict(),a.out.with_name(f'{a.out.stem}-l{i}-{key}.pt'))
        result['layers'][str(i)]=run_layer(model,layer,*data,a.ranks,a.bits,a.skip_rank,a.steps,a.seed,a.lr,a.every,a.objectives,save); persist()

if __name__=='__main__': main()
