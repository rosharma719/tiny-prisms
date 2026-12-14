"""Controlled five-seed mechanism test, not an end-to-end JEPA reproduction."""
import argparse
import json, torch as t
from .sadl import supply_loss, diagnostics, excitation, transmission

def demand(z): return (1-z.std(0, unbiased=False)).relu().mean()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',default='sadl_smoke_results.json')
    args=ap.parse_args()
    t.set_num_threads(2)
    rows=[]
    for seed in range(5):
        g=t.Generator().manual_seed(seed); x=t.randn(256,16,generator=g); w=t.randn(16,16,generator=g)*.03
        b0=t.randn(16,generator=g)*4
        for arm in ['endpoint','sadl']:
            b=t.nn.Parameter(b0.clone()); opt=t.optim.Adam([b],lr=.05)
            def feats():
                h=x@w+b; z=(h-h.mean(0))/(h.var(0,unbiased=False)+1e-5).sqrt(); return h,z
            h,z=feats(); before=diagnostics(h); z_before=diagnostics(z)
            for step in range(200):
                h,z=feats(); l=demand(z); s,met=supply_loss(h,z,demand)
                opt.zero_grad(); (l+(.01*s if arm=='sadl' else 0)).backward();opt.step()
            h,z=feats(); s,met=supply_loss(h,z,demand)
            rows.append(dict(seed=seed,arm=arm,before=before,after=diagnostics(h),endpoint_before=z_before,endpoint_after=diagnostics(z),loss=float(s.detach()),metrics={k:float(v) for k,v in met.items()}))
    h=t.randn(64,8,requires_grad=True); z=t.randn(64,8,requires_grad=True)
    s,met=supply_loss(h,z,demand);s.backward();assert z.grad is None and t.isfinite(h.grad).all()
    q=t.linalg.qr(t.randn(8,8)).Q
    assert t.allclose(excitation(h),excitation(3*h@q),atol=1e-5)
    assert t.allclose(transmission(h,z),transmission(3*h@q,z),atol=1e-5)
    with open(args.out,'w') as f: json.dump(rows,f,indent=2)
    for arm in ['endpoint','sadl']:
        rr=[r for r in rows if r['arm']==arm]
        print(arm,{k:round(sum(r['after'][k] for r in rr)/5,6) for k in rr[0]['after']},'Z',round(sum(r['endpoint_after']['variation_fraction'] for r in rr)/5,6),'loss',round(sum(r['loss'] for r in rr)/5,5))

if __name__=='__main__': main()
