import numpy as np,json
# Unseen operators and views; paired anchors are separate from transition queries.
def run(seed):
 r=np.random.default_rng(seed); d=8; rows=[]
 for n in [0,2,4,8,16,32]:
  scores=[]
  for _ in range(128):
   A=r.normal(size=(d,d))/np.sqrt(d); Q,R=[np.linalg.qr(r.normal(size=(d,d)))[0] for _ in range(2)]
   x=r.normal(size=(32,d)); M=np.linalg.lstsq(x@Q,x@A@Q,rcond=None)[0]
   a=r.normal(size=(n,d)); b=a@Q; c=a@R
   u,_,v=np.linalg.svd(c.T@b); H=u@v
   t=r.normal(size=(64,d)); target=t@A@R
   mse=lambda p:float(np.mean((p-target)**2))
   scores.append([mse(t@R@M),mse(t@R@H@M@H.T),mse(t@R@(R.T@Q)@M@(Q.T@R))])
  rows.append(dict(anchors=n,unaligned=np.mean(scores,0)[0],aligned=np.mean(scores,0)[1],oracle=np.mean(scores,0)[2]))
 return rows
if __name__=='__main__':print(json.dumps([run(s) for s in range(3)],indent=2))
