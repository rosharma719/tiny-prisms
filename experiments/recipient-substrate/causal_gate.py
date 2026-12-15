import numpy as np
import json
# Two distinct mechanisms agree on natural states (a=b).
# Interventions break this observational equivalence.
def run(seed):
 r=np.random.default_rng(seed); n=4096
 kind=r.integers(0,2,n); a=r.normal(size=(n,8)); b=a.copy()
 def step(a,b,k): return np.where(k[:,None]==0,a,b)
 natural=step(a,b,kind)
 # Natural traces and outputs are identical under both hypotheses.
 guess=r.integers(0,2,n)
 edit=b+r.uniform(.5,1.5,size=b.shape)
 observed=step(a,edit,kind)
 inferred=(np.abs(observed-edit).mean(1)<np.abs(observed-a).mean(1)).astype(int)
 # Independent held-out states, different edit direction.
 x=r.normal(size=(n,32)); y=x-r.uniform(.5,1.5,size=x.shape)
 target=step(x,y,kind)
 return dict(seed=seed, natural_identification=float((guess==kind).mean()), intervention_identification=float((inferred==kind).mean()), natural_execution_mse=float(np.mean((step(x,y,guess)-target)**2)), intervention_execution_mse=float(np.mean((step(x,y,inferred)-target)**2)))
if __name__=='__main__': print(json.dumps([run(s) for s in range(3)],indent=2))
