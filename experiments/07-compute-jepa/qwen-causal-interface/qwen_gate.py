"""Qwen microscope / causal interface / recipient adapter qualification.
Run with local HF model directories. No network access required. --smoke is NOT Qwen.
"""
import argparse, json, math, time
from pathlib import Path
from dataclasses import dataclass
import torch as t
from torch import nn
from torch.nn import functional as F

@dataclass
class Case:
    base: list; donor: list; cf: list; marker: int; donor_marker: int; cf_marker: int
    u: int; v: int; y: int; yd: int; yc: int
    prompts: tuple = ()


def data(tok, count, seed, n=6):
    # Different random maps per example; donor final answer deliberately differs
    # from base counterfactual. The marker precedes the second map in all prompts.
    import random
    rng=random.Random(seed); symbols=[chr(65+i) for i in range(n)]
    def make(a,b,s):
        p='First map: '+ '; '.join(f'{symbols[i]} -> {symbols[j]}' for i,j in enumerate(a))+f'. Start: {symbols[s]}. Apply the first map to Start. Intermediate state'
        q=':\nSecond map: '+ '; '.join(f'{symbols[i]} -> {symbols[j]}' for i,j in enumerate(b))+'. Apply the second map to the intermediate state. Final answer:'
        pp=tok.encode(p,add_special_tokens=False); qq=tok.encode(q,add_special_tokens=False)
        assert pp and qq
        return pp+qq,len(pp)-1,(p,q)
    out=[]; seen=set()
    while len(out)<count:
        a=rng.sample(range(n),n); b=rng.sample(range(n),n); d=rng.sample(range(n),n); s,r=rng.sample(range(n),2)
        u,v=a[s],a[r]; y,yd,yc=b[u],d[v],b[v]
        if yd==yc or yd==y: continue
        key=(tuple(a),tuple(b),s)
        if key in seen:continue
        seen.add(key); x,m,pt=make(a,b,s); xd,md,pd=make(a,d,r); xc,mc,pc=make(a,b,r)
        out.append(Case(x,xd,xc,m,md,mc,u,v,y,yd,yc,(pt,pd,pc)))
    return out


def retokenize(cases,tok):
    rows=[]
    for c in cases:
        seq=[]; marks=[]
        for p,q in c.prompts:
            a=tok.encode(p,add_special_tokens=False); b=tok.encode(q,add_special_tokens=False)
            assert a and b
            seq.append(a+b);marks.append(len(a)-1)
        rows.append(Case(*seq,*marks,c.u,c.v,c.y,c.yd,c.yc,c.prompts))
    return rows


def candidate_ids(tok,n):
    rows=[tok.encode(' '+chr(65+i),add_special_tokens=False) for i in range(n)]
    assert all(len(x)==1 for x in rows) and len({x[0] for x in rows})==n, 'need distinct single-token answer symbols'
    return [x[0] for x in rows]


def batch(cases, kind, pad, dev):
    rows=[getattr(c,kind) for c in cases]; marks=[getattr(c,{'base':'marker','donor':'donor_marker','cf':'cf_marker'}[kind]) for c in cases]
    ends=t.tensor([len(x)-1 for x in rows],device=dev); ids=t.full((len(rows),int(ends.max())+1),pad,dtype=t.long,device=dev)
    for i,row in enumerate(rows):ids[i,:len(row)]=t.tensor(row,device=dev)
    mask=t.arange(ids.shape[1],device=dev)[None]<=ends[:,None]
    return ids,mask.long(),t.tensor(marks,device=dev),ends


def first(v):return v[0] if isinstance(v,tuple) else v

def replace(v,h):return (h,*v[1:]) if isinstance(v,tuple) else h

class Adapter(nn.Module):
    def __init__(self,width,rank,latent):
        super().__init__(); self.down=nn.Linear(width,rank); self.up=nn.Linear(rank,width,bias=False); self.bridge=nn.Linear(rank,latent)
        nn.init.normal_(self.up.weight,std=.01)
    def forward(self,h):
        a=F.gelu(self.down(F.layer_norm(h.float(),(h.shape[-1],))))
        return h+self.up(a).to(h.dtype),self.bridge(a)

class LoRA(nn.Module):
    """Standard low-rank linear update at one native MLP projection, all positions."""
    def __init__(self,linear,budget):
        super().__init__(); ni,no=linear.in_features,linear.out_features
        self.rank=max(1,min(ni,no,round(budget/(ni+no))))
        self.a=nn.Linear(ni,self.rank,bias=False);self.b=nn.Linear(self.rank,no,bias=False)
        nn.init.zeros_(self.b.weight)
    def forward(self,x):return self.b(self.a(x.float()))


def lora_site(layer):
    if hasattr(layer,'mlp') and hasattr(layer.mlp,'down_proj'):return layer.mlp.down_proj
    return layer.ff  # random smoke model only

class Interface:
    def __init__(self,model,pad,ids,device):
        self.model=model.eval().requires_grad_(False);self.pad=pad;self.device=device
        self.layers=model.model.layers; self.width=model.config.hidden_size
        head=model.get_output_embeddings(); self.w=head.weight.detach()[ids]; self.b=None if getattr(head,'bias',None) is None else head.bias.detach()[ids]
    def run(self,cases,kind='base',capture=(),adapter=None,layer=None,patch=None):
        ids,mask,marks,ends=batch(cases,kind,self.pad,self.device);idx=t.arange(len(cases),device=self.device); taps={};z=None;handles=[]
        def hook(i):
            def fn(mod,args,out):
                nonlocal z
                h=first(out); marker=h[idx,marks]
                if adapter is not None and not isinstance(adapter,LoRA) and i==layer:
                    marker,z=adapter(marker)
                if patch is not None and i==layer:marker=patch.to(h.dtype)
                if (adapter is not None or patch is not None) and i==layer:
                    h=h.clone();h[idx,marks]=marker;out=replace(out,h)
                if i in capture:taps[i]=marker
                return out
            return fn
        try:
            if isinstance(adapter,LoRA):
                def low_rank(mod,args,out):return out+adapter(args[0]).to(out.dtype)
                handles.append(lora_site(self.layers[layer]).register_forward_hook(low_rank))
            for i in sorted(set(capture)|({layer} if layer is not None else set())):handles.append(self.layers[i].register_forward_hook(hook(i)))
            h=self.model.model(input_ids=ids,attention_mask=mask,use_cache=False,return_dict=True).last_hidden_state[idx,ends]
            logits=F.linear(h.float(),self.w.float(),None if self.b is None else self.b.float())
            return logits,taps,z
        finally:
            for handle in handles:handle.remove()


def score(logits, labels):return float((logits.argmax(-1)==labels).float().mean())
def target(cases,name,dev):return t.tensor([getattr(c,name) for c in cases],device=dev)

def chunks(xs,bs):
    for i in range(0,len(xs),bs):yield xs[i:i+bs]

@t.no_grad()
def observe(iface,cases,layers,bs):
    out={k:[] for k in ['base','donor','cf']}; taps={k:{l:[] for l in layers} for k in out}
    for c in chunks(cases,bs):
        for k in out:
            logits,states,_=iface.run(c,k,capture=layers);out[k].append(logits.cpu())
            for l in layers:taps[k][l].append(states[l].float().cpu())
    return {k:t.cat(v) for k,v in out.items()},{k:{l:t.cat(v) for l,v in d.items()} for k,d in taps.items()}

@t.no_grad()
def patch_logits(iface,cases,layer,donor,bs,adapter=None):
    out=[]
    for i in range(0,len(cases),bs):
        c=cases[i:i+bs];p=donor[i:i+len(c)].to(iface.device);out.append(iface.run(c,layer=layer,patch=p,adapter=adapter)[0].cpu())
    return t.cat(out)


def teacher_scores(obs,cases):return {k:score(obs[k],target(cases,l,'cpu')) for k,l in [('base','y'),('donor','yd'),('cf','yc')]}

def edit_scores(pred,clean,cases):
    y=target(cases,'yc','cpu'); yd=target(cases,'yd','cpu');base=target(cases,'y','cpu')
    clean_correct=clean.argmax(-1)==base
    correct=pred.argmax(-1)==y
    return dict(correct_alternative=score(pred,y),donor_answer=score(pred,yd),base_answer=score(pred,base),changed=float((pred.argmax(-1)!=clean.argmax(-1)).float().mean()),
                correct_and_changed_from_correct_base=float((clean_correct&correct).float().mean()),
                conditional_on_clean_correct=float(correct[clean_correct].float().mean()) if clean_correct.any() else None)



def fit_pca(h,k):
    mu=h.mean(0);_,s,v=t.linalg.svd(h-mu,full_matrices=False);k=min(k,len(s),h.shape[0]-1); basis=v[:k].T;scale=(s[:k]/math.sqrt(max(1,len(h)-1))).clamp_min(1e-4)
    return lambda x:(x-mu)@basis/scale, k


def ridge_accuracy(x,y,xq,yq,n):
    x=t.cat([x,t.ones(len(x),1)],-1);xq=t.cat([xq,t.ones(len(xq),1)],-1);w=t.linalg.solve(x.T@x+.1*t.eye(x.shape[1]),x.T@F.one_hot(y,n).float());return score(xq@w,yq)


def distill(x,y):return F.kl_div(x.log_softmax(-1),y.softmax(-1),reduction='batchmean')

@t.no_grad()
def assess_student(iface,cases,adapter,layer,bs,teacher_obs,teacher_edits,n):
    obs={k:[] for k in ['base','donor','cf']};taps={k:[] for k in obs};bridges=[];ed=[];sham=[]
    for c in chunks(cases,bs):
        for k in obs:
            p,h,z=iface.run(c,k,adapter=adapter,layer=layer,capture=[layer]);obs[k].append(p.cpu());taps[k].append(h[layer].float().cpu())
            if k=='base' and z is not None:bridges.append(z.float().cpu())
        ed.append(iface.run(c,adapter=adapter,layer=layer,patch=taps['donor'][-1].to(iface.device))[0].cpu());sham.append(iface.run(c,adapter=adapter,layer=layer,patch=taps['base'][-1].to(iface.device))[0].cpu())
    obs={k:t.cat(v) for k,v in obs.items()};taps={k:t.cat(v) for k,v in taps.items()};ed=t.cat(ed);sham=t.cat(sham)
    return dict(gold=teacher_scores(obs,cases),teacher_agreement={k:score(v,teacher_obs[k].argmax(-1)) for k,v in obs.items()},edit=edit_scores(ed,obs['base'],cases),teacher_edit_agreement=score(ed,teacher_edits.argmax(-1)),sham_agreement=score(sham,obs['base'].argmax(-1))),taps['base'],t.cat(bridges) if bridges else None


def fit_student(iface,train,test,train_obs,test_obs,train_h,test_h,train_edit,test_edit,tl,sl,args,arm):
    t.manual_seed(args.seed);transform,k=fit_pca(train_h['base'][tl],args.latent); z={v:transform(train_h[v][tl]).to(iface.device) for v in train_h}; model=Adapter(iface.width,args.rank,k).to(iface.device);budget=sum(p.numel() for p in model.parameters());model=LoRA(lora_site(iface.layers[sl]),budget).to(iface.device) if arm=='gold_lora' else model;opt=t.optim.AdamW(model.parameters(),lr=args.lr);g=t.Generator().manual_seed(args.seed+1); history=[];start=time.perf_counter()
    for step in range(1,args.steps+1):
        idx=t.randint(len(train),(args.batch,),generator=g); c=[train[i] for i in idx.tolist()];loss=0.; states={}
        for kind in ('base','donor','cf'):
            p,h,latent=iface.run(c,kind,adapter=model,layer=sl,capture=[sl]);states[kind]=h[sl]
            if arm in ('gold_adapter','gold_lora'):
                label={'base':'y','donor':'yd','cf':'yc'}[kind]
                loss=loss+F.cross_entropy(p,target(c,label,iface.device))/3
            else:
                loss=loss+distill(p,train_obs[kind][idx].to(iface.device))/3
            if arm in ('trace','causal_trace'):
                loss=loss+args.trace_weight*F.mse_loss(latent,z[kind][idx.to(iface.device)])/3
        if arm in ('causal_behavior','causal_trace'):
            p,_,_=iface.run(c,adapter=model,layer=sl,patch=states['donor']);loss=loss+distill(p,train_edit[idx].to(iface.device))
        opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
        if step in {1,args.steps,*[j for j in (25,100,250,500,1000) if j<=args.steps]}:
            row={'step':step,'loss':float(loss.detach()),'seconds':time.perf_counter()-start};print(arm,row,flush=True);history.append(row)
    # Fit probe only on training samples; compare native recipient and adapters separately.
    fit,tfit,bfit=assess_student(iface,train,model,sl,args.batch,train_obs,train_edit,args.symbols)
    ev,te,btest=assess_student(iface,test,model,sl,args.batch,test_obs,test_edit,args.symbols)
    ev['intermediate_probe']=ridge_accuracy(tfit,target(train,'u','cpu'),te,target(test,'u','cpu'),args.symbols)
    target_z=transform(test_h['base'][tl]);center=target_z-target_z.mean(0)
    ev['bridge_teacher_latent_r2']=float(1-(btest-target_z).square().mean()/center.square().mean().clamp_min(1e-8)) if btest is not None and arm in ('trace','causal_trace') else None
    if isinstance(model,LoRA):ev.update(lora_rank=model.rank,adapter_parameter_target=budget)
    # All recipient base parameters remain frozen and gradient-free.
    assert not any(p.grad is not None for p in iface.model.parameters())
    ev['fit']=fit;ev['history']=history;ev['parameters']=sum(p.numel() for p in model.parameters());ev['seconds']=time.perf_counter()-start
    return ev,model

# Tiny random causal transformer used ONLY to test code paths, not for research evidence.
class ToyTokenizer:
    pad_token_id=0; eos_token_id=1
    def encode(self,s,add_special_tokens=False):
        if len(s)==2 and s[0]==' ' and s[1].isupper():return [2+ord(s[1])-65]
        return [32+ord(c)%96 for c in s]
class ToyLayer(nn.Module):
    def __init__(self,d):super().__init__();self.qkv=nn.Linear(d,3*d);self.out=nn.Linear(d,d);self.ff=nn.Linear(d,d);self.norm=nn.LayerNorm(d)
    def forward(self,x,mask):
        q,k,v=self.qkv(x).chunk(3,-1);att=q@k.transpose(-1,-2)/math.sqrt(q.shape[-1]);bad=t.triu(t.ones(x.shape[1],x.shape[1],device=x.device,dtype=t.bool),1)[None]|(~mask.bool())[:,None,:];att=att.masked_fill(bad,-1e4);return self.norm(x+self.out(att.softmax(-1)@v)+F.gelu(self.ff(x)))
class ToyCore(nn.Module):
    def __init__(self,d=24):super().__init__();self.embed=nn.Embedding(128,d);self.layers=nn.ModuleList([ToyLayer(d) for _ in range(3)])
    def forward(self,input_ids,attention_mask,**kwargs):
        from types import SimpleNamespace
        h=self.embed(input_ids)
        for layer in self.layers:h=layer(h,attention_mask)
        return SimpleNamespace(last_hidden_state=h)
class ToyModel(nn.Module):
    def __init__(self):
        super().__init__();from types import SimpleNamespace
        self.config=SimpleNamespace(hidden_size=24);self.model=ToyCore();self.head=nn.Linear(24,128,bias=False)
    def get_output_embeddings(self):return self.head


def load(path,device):
    from transformers import AutoModelForCausalLM,AutoTokenizer
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
    dtype=t.bfloat16 if device.type in ('cuda','mps') else t.float32
    m=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,dtype=dtype,attn_implementation='sdpa').to(device)
    return m,tok


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--teacher');p.add_argument('--recipient');p.add_argument('--out',default='qwen_gate_results.json');p.add_argument('--device',default='auto');p.add_argument('--seed',type=int,default=17);p.add_argument('--symbols',type=int,default=6);p.add_argument('--cal',type=int,default=64);p.add_argument('--train',type=int,default=256);p.add_argument('--test',type=int,default=128);p.add_argument('--batch',type=int,default=4);p.add_argument('--steps',type=int,default=250);p.add_argument('--rank',type=int,default=64);p.add_argument('--latent',type=int,default=32);p.add_argument('--lr',type=float,default=.001);p.add_argument('--trace-weight',type=float,default=.25);p.add_argument('--functional-gate',type=float,default=.9);p.add_argument('--causal-gate',type=float,default=.7);p.add_argument('--arms',nargs='+',default=['gold_adapter','gold_lora','behavior','trace','causal_behavior','causal_trace']);p.add_argument('--allow-same-checkpoint',action='store_true');p.add_argument('--smoke',action='store_true');p.add_argument('--preflight-only',action='store_true');a=p.parse_args();t.manual_seed(a.seed);t.set_num_threads(2)
    if a.smoke:a.cal,a.train,a.test,a.batch,a.steps,a.rank,a.latent=6,12,6,3,2,8,4
    device=t.device(('cuda' if t.cuda.is_available() else 'mps' if t.backends.mps.is_available() else 'cpu') if a.device=='auto' else a.device)
    if not a.smoke and (not a.teacher or not a.recipient):p.error('local --teacher and --recipient required')
    if not 5<=a.symbols<=26 or a.rank<1 or a.latent<1 or a.train<2 or a.steps<1:p.error('invalid dimensions')
    if not set(a.arms)<= {'gold_adapter','gold_lora','behavior','trace','causal_behavior','causal_trace'}:p.error('unknown arm')
    if not a.smoke and not a.allow_same_checkpoint and Path(a.teacher).resolve()==Path(a.recipient).resolve():p.error('use distinct checkpoints; --allow-same-checkpoint is debugging only')
    result={'config':vars(a),'device':str(device),'scope':'random tiny hook smoke, NOT Qwen' if a.smoke else 'local pretrained teacher; constrained candidate choice, novel instance mappings not novel operation families'}
    def save():Path(a.out).parent.mkdir(parents=True,exist_ok=True);Path(a.out).write_text(json.dumps(result,indent=2))
    teacher,tok=(ToyModel().to(device),ToyTokenizer()) if a.smoke else load(a.teacher,device)
    ids=candidate_ids(tok,a.symbols);pad=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id;T=Interface(teacher,pad,ids,device)
    cal=data(tok,a.cal,a.seed+100,a.symbols);train=data(tok,a.train,a.seed+200,a.symbols);test=data(tok,a.test,a.seed+300,a.symbols)
    # Check no exact base prompt collision across splits.
    sets=[{tuple(c.base) for c in cs} for cs in (cal,train,test)];assert not any(sets[i]&sets[j] for i in range(3) for j in range(i))
    layers=sorted({min(len(T.layers)-2,max(0,int(len(T.layers)*f)-1)) for f in (.25,.5,.75)})
    co,ch=observe(T,cal,layers,a.batch);result['teacher_cal_clean']=teacher_scores(co,cal);scan=[]
    # Explicitly check causal prefix isolation: base/counterfactual have different start,
    # donor/counterfactual have identical prefixes but different second maps.
    result['prefix_isolation_max_error']={str(l):float((ch['donor'][l]-ch['cf'][l]).abs().max()) for l in layers}
    if max(result['prefix_isolation_max_error'].values())>0.05:raise RuntimeError('causal prefix isolation failed')
    for layer in layers:
        e=patch_logits(T,cal,layer,ch['donor'][layer],a.batch);s=patch_logits(T,cal,layer,ch['base'][layer],a.batch);scan.append(dict(layer=layer,**edit_scores(e,co['base'],cal),sham=score(s,co['base'].argmax(-1))))
    result['scan']=scan;tl=max(scan,key=lambda r:r['correct_and_changed_from_correct_base'])['layer'];result['selected_teacher_layer']=tl;save()
    if not a.smoke and (min(result['teacher_cal_clean'].values())<a.functional_gate or max(r['correct_and_changed_from_correct_base'] for r in scan)<a.causal_gate or min(r['sham'] for r in scan)<.99):result['status']='stopped: teacher functional or internal-edit qualification failed on calibration';save();print(result['status']);return
    te,eh=observe(T,test,[tl],a.batch);te_edit=patch_logits(T,test,tl,eh['donor'][tl],a.batch);result['teacher_test_clean']=teacher_scores(te,test);result['teacher_test_edit']=edit_scores(te_edit,te['base'],test)
    result['teacher_test_sham']=score(patch_logits(T,test,tl,eh['base'][tl],a.batch),te['base'].argmax(-1))
    result['teacher_test_shuffled']=edit_scores(patch_logits(T,test,tl,eh['donor'][tl].roll(1,0),a.batch),te['base'],test)
    if not a.preflight_only:
        tr,th=observe(T,train,[tl],a.batch);tr_edit=patch_logits(T,train,tl,th['donor'][tl],a.batch)
        z,k=fit_pca(th['base'][tl],a.latent);result['teacher_intermediate_probe']=ridge_accuracy(z(th['base'][tl]),target(train,'u','cpu'),z(eh['base'][tl]),target(test,'u','cpu'),a.symbols)
    n_layers=len(T.layers);del T,teacher
    if device.type=='cuda':t.cuda.empty_cache()
    recipient,rtok=(ToyModel().to(device),ToyTokenizer()) if a.smoke else load(a.recipient,device)
    # Semantic cases are identical but each model uses its own tokenizer/marker.
    train,test=retokenize(train,rtok),retokenize(test,rtok)
    rids=candidate_ids(rtok,a.symbols);rpad=rtok.pad_token_id if rtok.pad_token_id is not None else rtok.eos_token_id
    S=Interface(recipient,rpad,rids,device);sl=min(len(S.layers)-2,round(tl/max(n_layers-1,1)*(len(S.layers)-1)));result['selected_recipient_layer']=sl
    ro,rh=observe(S,test,[sl],a.batch);re=patch_logits(S,test,sl,rh['donor'][sl],a.batch);result['frozen_recipient']={'gold':teacher_scores(ro,test),'edit':edit_scores(re,ro['base'],test)}
    if a.preflight_only:
        result['status']='preflight complete; compare held-out teacher and frozen recipient before training';save();print(result['status']);return
    rtr,rth=observe(S,train,[sl],a.batch);result['frozen_recipient']['intermediate_probe']=ridge_accuracy(rth['base'][sl],target(train,'u','cpu'),rh['base'][sl],target(test,'u','cpu'),a.symbols);save()
    if not a.smoke and (min(result['teacher_test_clean'].values())<a.functional_gate or result['teacher_test_edit']['correct_and_changed_from_correct_base']<a.causal_gate or result['teacher_test_sham']<.99):
        result['status']='stopped: teacher held-out qualification failed';save();print(result['status']);return
    result['arms']={}
    result['accounting']={'teacher_cal_forward_examples':len(cal)*(3+2*len(layers)),'teacher_train_test_forward_examples':4*(len(train)+len(test))+2*len(test),'student_training_forward_examples_per_arm':{arm:a.steps*a.batch*(4 if arm.startswith('causal') else 3) for arm in a.arms},'note':'counts exclude student evaluation; wall seconds logged; FLOPs not measured'}
    for arm in a.arms:
        ev,m=fit_student(S,train,test,tr,te,th,eh,tr_edit,te_edit,tl,sl,a,arm);result['arms'][arm]=ev;save();t.save(m.state_dict(),str(Path(a.out).with_suffix(''))+'-'+arm+'.pt')
    result['status']='smoke completed' if a.smoke else 'completed; evaluate preregistered fidelity gates; no claim of novel family acquisition';save()
    print(json.dumps({'status':result['status'],'scan':scan,'arms':{k:{'gold':v['gold'],'edit':v['edit']} for k,v in result['arms'].items()}},indent=2))

if __name__=='__main__':main()
