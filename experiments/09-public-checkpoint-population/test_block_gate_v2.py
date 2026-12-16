"""CPU smoke tests; no public checkpoint download."""
import unittest
from types import SimpleNamespace
import torch
from block_gate_v2 import capacity, quantize, predictor, nll, collect

class TestV2(unittest.TestCase):
    def test_solver(self):
        torch.manual_seed(3)
        x=torch.randn(256,8); q=torch.randn(64,8); w=torch.randn(8,16); u=torch.randn(16,8)
        f=lambda z: torch.tanh(z@w)@u
        r,c=capacity(x,f(x),torch.arange(256)//16,q,f(q),[4,8],steps=40,every=5)
        self.assertEqual(len(r),5)
        for row in r:
            if row['arm']=='varpro':
                self.assertLessEqual(row['validation_nmse'],next(x['validation_nmse'] for x in r if x['arm']=='fixed' and x['rank']==row['rank'])+1e-9)
        self.assertTrue(all(torch.isfinite(predictor(v,q)).all() for v in c.values()))
    def test_quant(self):
        m=torch.nn.Sequential(torch.nn.Linear(8,16),torch.nn.GELU(),torch.nn.Linear(16,8))
        for k,expected in [(4,320),(8,448)]:
            mm,b=quantize(m,k); self.assertEqual(b,expected); self.assertEqual(mm(torch.randn(64,8)).shape,(64,8))
    def test_graft(self):
        class Fake(torch.nn.Module):
            def __init__(self):
                super().__init__(); self.emb=torch.nn.Embedding(9,8); self.mlp=torch.nn.Linear(8,8); self.head=torch.nn.Linear(8,9)
            def forward(self,input_ids,use_cache=False):
                return SimpleNamespace(logits=self.head(self.mlp(self.emb(input_ids))))
        m=Fake(); inputs=[{'input_ids':torch.tensor([[1,2,3,4]])}]; a=nll(m,inputs); orig=m.mlp
        self.assertAlmostEqual(a,nll(m,inputs,m,orig),places=6); self.assertIs(m.mlp,orig)
        calls=[]; h=orig.register_forward_hook(lambda *args:calls.append(1)); nll(m,inputs,m,lambda x:x); h.remove()
        self.assertFalse(calls); self.assertIs(m.mlp,orig)
        x,y,d=collect(m,orig,inputs); self.assertEqual(x.shape,y.shape); self.assertEqual(x.shape,(4,8)); self.assertEqual(d.shape,(4,))
if __name__=='__main__': unittest.main()
