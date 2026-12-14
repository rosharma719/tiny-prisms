"""Posthoc verifier only: exhaustive finite-state equivalence to task algorithms.
Never used in extraction or selection. Also tests independent operation composition.
"""
import json,collections,itertools
import numpy as np
import torch as t
from teachers import ROOT,gold,Teacher
from extract import Machine

def reference(task):
    if task=='alternating3':
        return Machine([[(2*s+b)%4 for b in (0,1)] for s in range(4)],[[int((s//2!=s%2) and (s%2!=b)) for b in (0,1)] for s in range(4)])
    d=int(task[3:]);return Machine([[(2*s+b)%d for b in (0,1)] for s in range(d)],[[(2*s+b)//d for b in (0,1)] for s in range(d)])

def verify(m,r):
    seen=set();q=collections.deque([(m.start,r.start,())]);mapping=collections.defaultdict(set)
    while q:
        a,b,p=q.popleft()
        if (a,b) in seen:continue
        seen.add((a,b));mapping[a].add(b)
        for x in (0,1):
            if m.out[a,x]!=r.out[b,x]:return dict(equivalent=False,witness=list(p+(x,)),visited=len(seen))
            q.append((m.trans[a,x],r.trans[b,x],p+(x,)))
    return dict(equivalent=True,witness=None,visited=len(seen),reachable_states=len(mapping),state_refinement=all(len(v)==1 for v in mapping.values()),reference_covered=len(set.union(*mapping.values()))==len(r.trans))

def load_rows():
    # First process snapshotted 8 teachers; use second process for all div7 and alternating3.
    a=[x for x in json.loads((ROOT/'extraction_first.json').read_text()) if x['task'] in ('div3','div5')]
    return a+json.loads((ROOT/'extraction.json').read_text())+json.loads((ROOT/'future.json').read_text())

def build(r):
    a=r['machine'];return Machine(a['transition'],a['output'],a['start'])

def main():
    t.set_num_threads(1);rows=load_rows();checks=[]
    for r in rows:
        checks.append({k:r[k] for k in ('task','seed','budget','arm')}| (verify(build(r),reference(r['task'])) if r.get('machine') else dict(equivalent=False,witness=None,status='no machine')))
    (ROOT/'certificates.json').write_text(json.dumps(checks,indent=2));out=[];g=t.Generator().manual_seed(2201);x=t.randint(2,(512,100),generator=g);tasks=sorted(set(r['task'] for r in rows));ts={}
    for task,seed in itertools.product(tasks,(0,1,2)):
        m=Teacher();m.load_state_dict(t.load(ROOT/f'{task}-{seed}.pt',weights_only=True));ts[task,seed]=m.eval()
    with t.no_grad():
      for arm,budget in itertools.product(('passive_behavior','passive_hidden','future_hidden'),(8,32,128)):
        for seed in (0,1,2):
            lookup={r['task']:build(r) for r in rows if r['arm']==arm and r['budget']==budget and r['seed']==seed and r.get('machine')}
            for a,b in itertools.permutations(tasks,2):
                if a not in lookup or b not in lookup:continue
                y=gold(gold(x,a),b);p=lookup[b].run(lookup[a].run(x.numpy())[0])[0];native=ts[b,seed](ts[a,seed](x)[0].argmax(-1))[0].argmax(-1).numpy();out.append(dict(arm=arm,budget=budget,seed=seed,first=a,second=b,gold_exact=float((p==y.numpy()).all(1).mean()),teacher_exact=float((p==native).all(1).mean())))
    (ROOT/'compositions.json').write_text(json.dumps(out,indent=2));print('certificates',len(checks),'compositions',len(out))
if __name__=='__main__':main()
