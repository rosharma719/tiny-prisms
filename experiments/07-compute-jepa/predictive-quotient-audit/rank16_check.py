"""Reproduce rank-16 interface at previous budget, test same fixed exhaustive panel."""
import argparse,json,torch as t
from product import Product,ROOT
from transfer import train
from exhaustive_futures import test

def main():
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);a=p.parse_args();t.set_num_threads(1);seed=a.seed
    m=Product();m.load_state_dict(t.load(ROOT/f'product-{seed}.pt',weights_only=True));m.eval().requires_grad_(False)
    op=train(m,seed,128,16,'state');t.save(op.state_dict(),ROOT/f'interchange-rank16-{seed}.pt')
    rows=[]
    for L in (4,16):
        for r in test(m,op,92111,L):
            r.update(seed=seed,prefix_length=L,rank=16);rows.append(r);print(seed,L,r['kind'],r['all_futures_exact'],r['fail_on_eligible'],flush=True)
    (ROOT/f'rank16_exhaustive_{seed}.json').write_text(json.dumps(rows,indent=2))
if __name__=='__main__':main()
