import numpy as np,json
def run(seed):
 r=np.random.default_rng(seed); d=8; out=[]
 for noise in [0,.01,.1]:
  for n in [8,16,32]:
   scores=[]
   for _ in range(128):
    A=r.normal(size=(d,d))/np.sqrt(d)
    def basis():
     U=np.linalg.qr(r.normal(size=(d,d)))[0]; V=np.linalg.qr(r.normal(size=(d,d)))[0];return U@np.diag(np.geomspace(.5,2,d))@V
    Q,R=basis(),basis(); x=r.normal(size=(32,d)); M=np.linalg.lstsq(x@Q,x@A@Q,rcond=None)[0]
    a=r.normal(size=(n,d)); b=a@Q+noise*r.normal(size=(n,d)); c=a@R+noise*r.normal(size=(n,d)); u,_,v=np.linalg.svd(c.T@b); H=u@v; L=np.linalg.lstsq(c,b,rcond=None)[0]; t=r.normal(size=(64,d)); target=t@A@R
    mse=lambda p:float(np.mean((p-target)**2))
    scores.append([mse(t@R@H@M@H.T),mse(t@R@L@M@np.linalg.pinv(L))])
   out.append(dict(noise=noise,anchors=n,orthogonal=np.mean(scores,0)[0],linear=np.mean(scores,0)[1]))
 return out
if __name__=='__main__':print(json.dumps([run(s) for s in range(3)],indent=2))
