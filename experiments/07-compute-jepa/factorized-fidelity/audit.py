"""Mechanism audit. Same teacher sequence queries across arms; no target labels beyond selected bit.
The hypothesis class is supplied to BOTH behavior and internal learners: unknown XOR update table.
Full-head behavior is an extra-information / equal-forward-count control, not equal bit budget.
"""
import torch as t, numpy as np, json, itertools, time
from pathlib import Path
from teachers import Teacher, panel, MASKS,D,A,ROOT
from collections import defaultdict
from math import log2
ALL=((t.arange(2**A)[:,None]>>t.arange(A))&1).float()
CHARS=((t.arange(2**D)[:,None]>>t.arange(D))&1).float()

def sig(a):return t.nn.functional.one_hot(a,A).cumsum(1)%2

def make_candidates(a):return (sig(a).float()@ALL.T)%2

def pick(a,q,answers,h=None,kind='behavior',full=None):
    s=make_candidates(a).flatten(0,1); q=q.flatten();y=answers.flatten().float(); n=len(y)
    allowed=t.stack([((s[q==j]==y[q==j,None]).all(0)) for j in range(D)])
    counts=allowed.sum(1); assert (counts>0).all()
    if full is not None:
        allowed=t.stack([((s==full[:,:,j].flatten()[:,None]).all(0)) for j in range(D)])
    if h is None:order=t.arange(2**A).float()
    else:
        # Candidate state labels derive ONLY from hypothesized update tables and observed inputs.
        # Score how simply they can be decoded from hidden states, with PRESS (leave-one-event-out).
        H=h.flatten(0,1).double();H=t.cat([H,t.ones(len(H),1,dtype=t.double)],1)
        # normalize only global scale; invariant to orthogonal basis change.
        H=H/H.square().mean().sqrt().clamp_min(1e-8)
        gram=H.T@H+0.3*t.eye(H.shape[1],dtype=t.double);P=H@t.linalg.solve(gram,H.T)
        err=(s.double()-P@s.double())/(1-P.diag()).clamp_min(1e-4)[:,None]
        order=err.square().mean(0).float()
    masked=t.where(allowed,order[None],t.inf);chosen=masked.argmin(1)
    # Uniform posterior exact identification probability: explicit information lower bound for uniform mask prior.
    return chosen,counts, float((1/counts.float()).prod())

def true_codes(f):return ((MASKS[f][:,None]>>t.arange(D))&1).T @ (2**t.arange(A))

def states_from(a,codes):return ((sig(a).float()@ALL[codes].T)%2).long()

def metrics(codes,f,a):
    v=true_codes(f);gold=states_from(a,v);out=states_from(a,codes)
    return dict(table_exact=bool((codes==v).all()),register_accuracy=float((codes==v).float().mean()),sequence_exact=float((out==gold).all(-1).all(-1).float().mean()),bit_accuracy=float((out==gold).float().mean()))

def active_design(n):
    # Same total selected-bit observations as n random length-8 sequences, but interventions/queries are designed.
    # Repeated length-one prefixes, each action queried on each register, no hidden state access.
    return [(i%A,(i//A)%D) for i in range(n)]

def active_pick(m,n):
    pairs=active_design(n);a=t.tensor([p[0] for p in pairs])[:,None];q=t.tensor([p[1] for p in pairs])[:,None];p,_=m(a);y=(p.gather(-1,q[...,None]).squeeze(-1)>0).long()
    return pick(a,q,y)

def features(s,interactions):
    sign=1-2*s.float();return (1-2*((s.float()@CHARS.T)%2)) if interactions else t.cat([t.ones(len(s),1),sign],1)

def edits(m,f,seed,K,code,oracle=False):
    g=t.Generator().manual_seed(32100+seed);a,q,s,y=panel(f,K,8,g);p,h=m(a)
    # Isolation diagnostic: use true state coordinates when oracle=True; else use extracted code.
    labels=s if oracle else states_from(a,code)
    base_a,_,base_s,_=panel(f,256,16,t.Generator().manual_seed(736+seed));_,bh=m(base_a);b=bh[:,-1];bs=base_s[:,-1] if oracle else states_from(base_a,code)[:,-1]
    idx=t.arange(len(b))%D;target=bs.clone();target[t.arange(len(b)),idx]^=1
    future,_,_,_=panel(f,256,12,t.Generator().manual_seed(876+seed))
    true=base_s[:,-1].clone();true[t.arange(len(b)),idx]^=1; gold=(states_from(future,true_codes(f))^true[:,None,:]);clean_gold=states_from(future,true_codes(f))^base_s[:,-1,None,:]
    clean=(m(future,b[None])[0]>0).long(); rows={}
    def measure(name,edit):
        pred=(m(future,edit[None])[0]>0).long();own=t.nn.functional.one_hot(idx,D).bool()[:,None,:].expand_as(gold);rows[name]=dict(changed_bit=float((pred[own]==gold[own]).float().mean()),unaffected=float((pred[~own]==clean[~own]).float().mean()),exact=float((pred==gold).all(-1).all(-1).float().mean()),clean_exact=float((clean==clean_gold).all(-1).all(-1).float().mean()),delta_norm=float((edit-b).norm(dim=1).mean()))
    for inter in (False,True):
        X=features(labels.flatten(0,1),inter);H=h.flatten(0,1);w=t.linalg.solve(X.T@X+.01*t.eye(X.shape[1]),X.T@H);delta=(features(target,inter)-features(bs,inter))@w;measure('interaction_delta' if inter else 'additive_delta',b+delta)
        if inter:
            noise=t.randn(delta.shape,generator=g);noise=noise/noise.norm(dim=1,keepdim=True).clamp_min(1e-8)*delta.norm(dim=1,keepdim=True);measure('norm_matched_random',b+noise)
    # Learn a linear operator for each input action from hidden transitions. No internal intervention supervision.
    previous=t.cat([m.init[None,None,:].expand(len(a),1,-1),h[:,:-1]],1); maps=[]
    for j in range(A):
        X=previous[a==j];Y=h[a==j];maps.append(t.linalg.solve(X.T@X+.001*t.eye(m.width),X.T@Y))
    # Abstract action combinations are obtained by solving the extracted table, not using native teacher weights.
    transforms=(ALL@ALL[code].T)%2
    out=b.clone();replay=b.clone();covered=[]
    for j in range(D):
        desired=t.nn.functional.one_hot(t.tensor(j),D).float();candidates=t.where((transforms==desired).all(1))[0]
        if not len(candidates):continue
        chosen=candidates[ALL[candidates].sum(1).argmin()];chosen=t.where(ALL[chosen]>0)[0];sel=idx==j;covered.append(j)
        for action in chosen.tolist():
            out[sel]=out[sel]@maps[action];replay[sel]=m(t.full((int(sel.sum()),1),action),replay[sel][None])[1][:,-1]
    measure('learned_transition_edit',out);measure('native_replay_oracle',replay);measure('sham',b)
    rows['covered_registers']=len(covered);return rows

@t.no_grad()
def main():
    t.set_num_threads(1);rows=[];edit_rows=[];diag=[]
    for f,seed in itertools.product(range(3),range(3)):
        m=Teacher(kind='multiplicative');m.load_state_dict(t.load(ROOT/f'multiplicative-{f}-{seed}.pt',weights_only=True));m.eval()
        aa,qq,ss,yy=panel(f,512,64,t.Generator().manual_seed(440));pp,hh=m(aa);qualified=float(((pp>0)==ss).all(-1).all(-1).float().mean());assert qualified>=.99
        # Estimate whether native coordinates are simple individual bits or mixtures/extra information.
        native=(m.gate.weight.T<0).long()@(2**t.arange(A));v=true_codes(f)
        diag.append(dict(family=f,seed=seed,qualified_exact=qualified,unique_native_signatures=len(native.unique()),direct_register_channels=[int((native==c).sum()) for c in v],native_span_rank=int(t.linalg.matrix_rank((1-2*((sig(aa).float()@ALL[native].T)%2)).flatten(0,1)).item())))
        for k in [1,2,4,8,16,32]:
            for rep in range(10):
                a,q,s,y=panel(f,k,8,t.Generator().manual_seed(99000+rep));p,h=m(a);full=(p>0).long();answers=full.gather(-1,q[...,None]).squeeze(-1)
                rot=t.linalg.qr(t.randn(m.width,m.width,generator=t.Generator().manual_seed(100+rep)))[0]
                shuffled=h.flatten(0,1)[t.randperm(k*8,generator=t.Generator().manual_seed(500+rep))].reshape_as(h)
                for arm,view,allout in [('behavior',None,None),('hidden',h,None),('rotated_hidden',h@rot,None),('shuffled_hidden',shuffled,None),('full_behavior',None,full)]:
                    start=time.perf_counter();code,counts,posterior=pick(a,q,answers,view,full=allout);rows.append(dict(family=f,seed=seed,k=k,rep=rep,arm=arm,counts=counts.tolist(),ambiguity_bits=float(counts.float().log2().sum()),posterior_exact=posterior,seconds=time.perf_counter()-start,**metrics(code,f,aa)))
                code,counts,posterior=active_pick(m,k*8);rows.append(dict(family=f,seed=seed,k=k,rep=rep,arm='active_behavior',counts=counts.tolist(),ambiguity_bits=float(counts.float().log2().sum()),posterior_exact=posterior,**metrics(code,f,aa)))
            if k in [2,4,8,16,32]:
                a,q,s,y=panel(f,k,8,t.Generator().manual_seed(32100+seed));p,h=m(a);answers=(p.gather(-1,q[...,None]).squeeze(-1)>0).long();code,_,_=pick(a,q,answers,h)
                for oracle in [True,False]:edit_rows.append(dict(family=f,seed=seed,k=k,oracle=oracle,code_exact=bool((code==true_codes(f)).all()),**edits(m,f,seed,k,code,oracle)))
        print('complete',f,seed,flush=True)
    (ROOT/'audit.json').write_text(json.dumps(dict(acquisition=rows,edits=edit_rows,teacher_geometry=diag),indent=2))
if __name__=='__main__':main()
