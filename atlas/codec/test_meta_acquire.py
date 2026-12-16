import unittest
import numpy as np
import torch
from atlas.codec.meta_acquire import counts_from_dist, hidden_gram, episode, Features

class TestMetaAcquire(unittest.TestCase):
    def test_diamond(self):
        A=np.zeros((1,4,4)); A[0,0,1:3]=1; A[0,1:3,3]=1
        np.testing.assert_allclose(counts_from_dist(A,np.array([[0,1,1,2]]),np.array([[1,0,0,0]]),np.ones((1,4),bool)),np.log1p([[1,1,1,2]]))
    def test_gram(self):
        r=np.random.default_rng(0); z=r.normal(size=(4,3,3,6,5)); R=np.linalg.qr(r.normal(size=(6,6)))[0]
        zr=np.einsum('blcdn,df->blcfn',z,R)
        np.testing.assert_allclose(hidden_gram(z),hidden_gram(zr),atol=1e-6)
    def test_grad(self):
        x=torch.randn(40,5,9); y=torch.randn(40,5,4); m=torch.ones(40,5,dtype=torch.bool); model=Features(9,8)
        p,v=episode((x,y,m),np.arange(8),(x,y,m),np.arange(8,16),2,model)
        (p-v).square().mean().backward()
        self.assertTrue(all(t.grad is not None and torch.isfinite(t.grad).all() for t in model.parameters()))
