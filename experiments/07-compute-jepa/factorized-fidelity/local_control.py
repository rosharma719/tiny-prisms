"""Compare source-transport to target-only supervised interchange learning.
Local calibration uses counterfactual triplets rather than passive paired states, so this
is an information-richer diagnostic, not an exact acquisition-cost match.
"""
import torch as t,json,time
from product import Product,ROOT
from product_interchange import sample,ev
from transfer import train

def main():
    t.set_num_threads(1);rows=[]
    for rec in json.loads((ROOT/'product_teachers.json').read_text()):
        seed=rec['seed'];m=Product();m.load_state_dict(t.load(ROOT/f'product-{seed}.pt',weights_only=True));m.eval().requires_grad_(False);test=sample(m,384,5512,16,16)
        for K in (4,16,48,64):
            start=time.perf_counter();op=train(m,seed,K,8);r=dict(seed=seed,K=K,seconds=time.perf_counter()-start,**ev(m,op,test));rows.append(r);print(r,flush=True)
    (ROOT/'local_control.json').write_text(json.dumps(rows,indent=2))
if __name__=='__main__':main()
