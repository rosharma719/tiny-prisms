"""Anonymous, ungrouped event clustering on output-only-trained modular teachers.
Operation ID is used to execute teacher, withheld from all learner features.
Same intervention query budget for behavioral and neural views.
"""
import json, torch as t, numpy as np
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from scipy.optimize import linear_sum_assignment
from pathlib import Path
import base as b
root=Path(__file__).parent
@t.no_grad()
def collect(seed, n=1536):
 g=t.Generator().manual_seed(1000+seed); m=b.Executor('shared');m.load_state_dict(t.load(root/f'teacher{seed}.pt',weights_only=True));m.eval()
 x=t.randint(b.V,(n,6),generator=g); r=t.randint(b.P,(n,),generator=g)
 def run(z):
  h=m.block(m.inp(F.one_hot(z,b.V).float())+m.rules(r)[:,None]); l=m.head(h);return h,l
 h,l=run(x);y=l.argmax(-1);beh=[];neural=[];hidden=[]; dep=[]; softdep=[]
 for j in range(6):
  z=x.clone();z[:,j]=(z[:,j]+1)%b.V;hh,ll=run(z)
  beh.append((F.one_hot(ll.argmax(-1),b.V)-F.one_hot(y,b.V)).float().flatten(1))
  neural.append((ll.softmax(-1)-l.softmax(-1)).flatten(1));hidden.append((hh-h).norm(dim=-1));dep.append((ll.argmax(-1)!=y).float());softdep.append((ll.softmax(-1)-l.softmax(-1)).norm(dim=-1))
 inp=t.cat([F.one_hot(x,b.V).flatten(1),F.one_hot(y,b.V).flatten(1)],-1).float()
 return {k:v.numpy() for k,v in dict(io=inp,behavior=t.cat(beh,-1),logits=t.cat(neural,-1),hidden=t.cat(hidden,-1),dep=t.cat(dep,-1),softdep=t.cat(softdep,-1),labels=r).items()}

def fit(tr,te,fields,seed,shuffle=False):
 rng=np.random.default_rng(seed);blocks=[];test=[]
 for k in fields:
  a=np.concatenate([i[k] for i in tr]);z=te[k].copy()
  if shuffle and k=='hidden':a=a[rng.permutation(len(a))];z=z[rng.permutation(len(z))]
  mu=a.mean(0);sd=np.sqrt(np.mean((a-mu)**2))*np.sqrt(a.shape[1])+1e-8
  blocks.append((a-mu)/sd);test.append((z-mu)/sd)
 X=np.concatenate(blocks,1);Y=np.concatenate(test,1); y=np.concatenate([i['labels'] for i in tr]);v=te['labels']
 model=KMeans(n_clusters=8,n_init=10,random_state=seed).fit(X);p=model.labels_;q=model.predict(Y);mat=np.zeros((8,8),int);np.add.at(mat,(p,y),1);a,c=linear_sum_assignment(-mat);lookup=np.zeros(8,int);lookup[a]=c
 return dict(ari=float(adjusted_rand_score(v,q)),accuracy=float((lookup[q]==v).mean()))
if __name__=='__main__':
 data=[collect(s) for s in [11,22,33]];rows=[]
 arms={'io':['io'],'behavior':['io','behavior'],'soft_behavior':['io','logits'],'behavior_dependency':['io','dep'],'soft_dependency':['io','softdep'],'hidden':['io','hidden'],'combined':['io','behavior','hidden'],'shuffled_hidden':['io','behavior','hidden']}
 for i,te in enumerate(data):
  for arm,fields in arms.items():
   row=dict(held_teacher=[11,22,33][i],arm=arm,**fit([d for j,d in enumerate(data) if j!=i],te,fields,19,arm=='shuffled_hidden'));rows.append(row);print(row,flush=True)
 (root/'events.json').write_text(json.dumps(rows,indent=2))
