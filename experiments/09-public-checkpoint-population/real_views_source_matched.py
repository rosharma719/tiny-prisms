import json, numpy as np, torch
from torch import nn
from sklearn.datasets import load_digits
torch.set_num_threads(2)
def fit(x,y,lam):
    return np.linalg.solve(x.T@x+lam*np.eye(x.shape[1]),x.T@y)
def bias(x): return np.column_stack([x,np.ones(len(x))])
def cv_ridge(x,y,prior=None):
    best=None
    for l in [.001,.01,.1,1.,10.,100.]:
        ai=np.linalg.inv(x.T@x+l*np.eye(x.shape[1])); c=ai@(x.T@y+(0 if prior is None else l*prior))
        e=(y-x@c)/(1-np.sum((x@ai)*x,axis=1))[:,None]
        loss=np.mean(e*e)
        if best is None or loss<best[0]:best=(loss,c)
    return best[1]
class Net(nn.Module):
    def __init__(self,conv):
        super().__init__();self.body=nn.Sequential(nn.Conv2d(1,12,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),nn.Flatten(),nn.Linear(192,32),nn.ReLU()) if conv else nn.Sequential(nn.Flatten(),nn.Linear(64,96),nn.Tanh(),nn.Linear(96,32),nn.Tanh());self.head=nn.Linear(32,10)
    def forward(self,x):return self.head(self.body(x))
def run():
    data=load_digits(); X=torch.tensor(data.images[:,None]/16,dtype=torch.float32); Y=torch.tensor(data.target); rows=[];qual=[]
    a=X.numpy()[:,0]; xx,yy=np.meshgrid(np.linspace(-1,1,8),np.linspace(-1,1,8)); mass=a.sum((1,2))+1e-6
    Z=np.column_stack([mass/64,(a*xx).sum((1,2))/mass,(a*yy).sum((1,2))/mass,np.abs(a-a[:,:,::-1]).mean((1,2))])
    for seed in [11,22,33,44,55]:
        rng=np.random.default_rng(seed);p=rng.permutation(len(X)); train,cal,src,sup,q=np.split(p,[900,1200,1400,1464]); z=(Z-Z[src].mean(0))/np.maximum(Z[src].std(0),1e-8)
        mods=[]
        for conv in [False,True]:
            torch.manual_seed(seed+int(conv)*100);m=Net(conv);opt=torch.optim.Adam(m.parameters(),lr=.003)
            for ep in range(35):
                for ix in np.array_split(rng.permutation(train),15):
                    opt.zero_grad();loss=nn.functional.cross_entropy(m(X[ix]),Y[ix]);loss.backward();opt.step()
            m.eval()
            with torch.no_grad(): f=m.body(X).numpy(); logits=m(X).numpy()
            qual.append(dict(seed=seed,arch='cnn' if conv else 'mlp',accuracy=float(np.mean(logits[q].argmax(1)==Y[q].numpy()))));mods.append((f,logits))
        for direction in [0,1]:
            fs,ls=mods[direction];ft,lt=mods[1-direction]
            fs=(fs-fs[cal].mean(0))/np.maximum(fs[cal].std(0),.05);ft=(ft-ft[cal].mean(0))/np.maximum(ft[cal].std(0),.05)
            source_c=cv_ridge(bias(fs[src]),z[src]); native_c=cv_ridge(bias(ft[src]),z[src]);
            pixels=bias(a.reshape(-1,64)); pixel_prior=cv_ridge(pixels[src],z[src]);
            align=fit(bias(ft[cal]),fs[cal],.1); wrong=fit(bias(ft[cal]),fs[rng.permutation(cal)],.1)
            def transfer(m):return np.vstack([m[:-1]@source_c[:-1],m[-1:]@source_c[:-1]+source_c[-1:]])
            prior=transfer(align); bad=transfer(wrong)
            for n in [4,8,16,32,64]:
                ix=sup[:n]; H=bias(ft[ix]);Q=bias(ft[q]); out={
                    'target_only':Q@cv_ridge(H,z[ix]),'matched_init':Q@cv_ridge(H,z[ix],prior),'shuffled_init':Q@cv_ridge(H,z[ix],bad),
                    'matched_no_refit':Q@prior,'target_source_labels':Q@native_c,
                    'logit_only':bias(lt[q])@cv_ridge(bias(lt[ix]),z[ix]),
                    'pixel_only':pixels[q]@cv_ridge(pixels[ix],z[ix]),
                    'pixel_source_only':pixels[q]@pixel_prior,
                    'pixel_source_refit':pixels[q]@cv_ridge(pixels[ix],z[ix],pixel_prior),
                    'pixel_source_pooled':pixels[q]@cv_ridge(pixels[np.r_[src,ix]],z[np.r_[src,ix]]),
                    'target_source_pooled':Q@cv_ridge(bias(ft[np.r_[src,ix]]),z[np.r_[src,ix]])}
                for name,pred in out.items():rows.append(dict(seed=seed,direction='mlp_to_cnn' if direction==0 else 'cnn_to_mlp',n=n,method=name,nmse=float(np.sum((pred-z[q])**2)/np.sum(z[q]**2))))
    summary={}
    for n in [4,8,16,32,64]:
        summary[str(n)]={m:float(np.mean([r['nmse'] for r in rows if r['n']==n and r['method']==m])) for m in sorted(set(r['method'] for r in rows))}
    return dict(qualification=qual,rows=rows,summary=summary)
if __name__=='__main__': print(json.dumps(run(),indent=2))
