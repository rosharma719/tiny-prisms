"""Numerical checks for graph conjugacy and hand-derived recurrent gradients."""
import numpy as np
import recurrent_graph as g

def test():
 r=g.rng(812); n=2; H,D,O=g.H,g.D,g.O
 p={'w':g.normal(r,(n,D,H),.5),'b':g.normal(r,(n,1,H),.1),'a':g.normal(r,(n,H,H),.21),'n':g.normal(r,(n,H,H),.24),'v':g.normal(r,(n,H,O),.4),'c':g.normal(r,(n,1,O),.1)}
 x,_,a=g.graphs(r,3,5); y=g.normal(r,(n,3,5,O)); q=g.xc.perm(r,n)
 np.testing.assert_allclose(g.forward(p,x,a),g.forward(g.change(p,q),x,a),rtol=1e-5,atol=1e-6)
 np.testing.assert_allclose(g.reorder(g.tokens(p),q),g.tokens(g.change(p,q)),rtol=0,atol=0)
 for ablate in [False,True]:
  grads=g.graph_grad(p,x,a,y,ablate)
  for name,v in p.items():
   for _ in range(3):
    ix=tuple(r.integers(i) for i in v.shape); old=v[ix]; eps=.002
    v[ix]=old+eps; plus=g.mse(g.forward(p,x,a,ablate=ablate),y); v[ix]=old-eps; minus=g.mse(g.forward(p,x,a,ablate=ablate),y); v[ix]=old
    np.testing.assert_allclose(grads[name][ix],(plus-minus)/(2*eps),atol=8e-5,rtol=.08,err_msg=f'{name} {ix} ablate={ablate}')
 print('Verified conjugacy and 36 recurrent finite-difference derivatives (natural and intervened).')
if __name__=='__main__':test()
