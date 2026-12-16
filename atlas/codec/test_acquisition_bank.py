import json, tempfile, unittest
from pathlib import Path
import numpy as np
from atlas.codec import acquisition_bank as b

class TestBank(unittest.TestCase):
    def test_predecessor(self):
        A=np.zeros((1,4,4)); A[0,0,1]=2; A[0,1,2]=3
        m=np.ones((1,4),bool); s=np.array([[1,0,0,0]])
        p=b.predecessor_features(A,A>0,s,m,np.array([[0,0,1,3]]))
        np.testing.assert_array_equal(p[0,:,0],[1,1,1,0]); np.testing.assert_array_equal(p[0,:,1],[0,1,2,-1]); np.testing.assert_array_equal(p[0,:,2],[0,2,5,-1])
    def test_rotation(self):
        r=np.random.default_rng(3); x=r.normal(size=(12,4,6)); q=r.normal(size=(8,4,6)); y=x@r.normal(size=(6,4)); mask=np.ones((12,4),bool); R=np.linalg.qr(r.normal(size=(6,6)))[0]
        a,_=b.fit_predict([x],mask,y,[q],np.arange(12)); c,_=b.fit_predict([x@R],mask,y,[q@R],np.arange(12)); np.testing.assert_allclose(a,c,atol=1e-9)
    def test_bank(self):
        r=np.random.default_rng(2); arrays={'meta':np.array(json.dumps({'net':'fixture','qualified_16':None}))}
        for split,B in [('support',10),('query',5)]:
            N,L,D=4,8,3; A=np.tile(np.triu(np.ones((N,N)),1),(B,1,1)); s=np.zeros((B,N)); s[:,0]=1; m=np.ones((B,N)); pi=np.zeros((B,L,N),np.int8); logits=r.normal(size=(B,L,N,N)).astype(np.float16); logits[:,:,:,0]=-np.inf
            fields=dict(A=A,adj=A>0,s1=s,m=m,decisions=pi,logits=logits,nodes=r.normal(size=(B,L+1,3,D,N)),fd=r.normal(size=(B,2,4,4,N,N)),cont=r.normal(size=(B,10,N,N)))
            for t in b.TARGETS: fields['target_'+t]=np.broadcast_to(np.arange(N) if t!='reach' else [1,1,1,0],(B,N))
            arrays.update({split+'/'+k:v for k,v in fields.items()})
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'bank.npz'; np.savez(p,**arrays); rows=b.evaluate(p,[4,8],[8],[2,4],[0]); self.assertEqual(len(rows),22); self.assertTrue(all(x['metrics']['hops']['nmse'] is not None for x in rows)); json.dumps(rows,allow_nan=False)
if __name__=='__main__': unittest.main()
