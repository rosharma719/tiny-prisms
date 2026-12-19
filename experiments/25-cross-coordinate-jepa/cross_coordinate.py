"""CPU mechanistic pilot. NumPy only. Exact hidden permutations, no algorithm labels in encoder training.
Run: OPENBLAS_NUM_THREADS=1 python cross_coordinate.py --out results.json
"""
import argparse, json, time
import numpy as np

H,D,O,FAMILIES,SEEDS=16,4,3,24,6
TOKEN=D+1+O+O
L=8

def rng(s): return np.random.default_rng(s)
def normal(r, shape, scale=1): return (r.standard_normal(shape)*scale).astype(np.float32)
def mse(a,b): return float(np.mean((a-b)**2))
class Adam:
    def __init__(self,p,lr): self.p=p; self.lr=lr; self.m={k:np.zeros_like(v) for k,v in p.items()}; self.v={k:np.zeros_like(v) for k,v in p.items()}; self.t=0
    def step(self,g):
        self.t+=1
        for k,p in self.p.items():
            d=g[k]; self.m[k]=.9*self.m[k]+.1*d; self.v[k]=.999*self.v[k]+.001*d*d
            p-=self.lr*(self.m[k]/(1-.9**self.t))/(np.sqrt(self.v[k]/(1-.999**self.t))+1e-8)

def teachers():
    r=rng(20261219); N=FAMILIES*SEEDS; fam=np.repeat(np.arange(FAMILIES),SEEDS); seed=np.tile(np.arange(SEEDS),FAMILIES)
    # Each family defines a distinct nonlinear regression, independent network initializations and samples.
    A=normal(r,(FAMILIES,D,7),.8); b=normal(r,(FAMILIES,7),.7); B=normal(r,(FAMILIES,7,O),.65)
    C=normal(r,(FAMILIES,D,O),.25); Q=normal(r,(FAMILIES,D,O),.2)
    def truth(x): return np.tanh(x@A[fam]+b[fam,None])@B[fam]+x@C[fam]+np.sin(1.4*x)@Q[fam]
    p={'w':normal(r,(N,D,H),.45),'b':normal(r,(N,1,H),.1),'v':normal(r,(N,H,O),.3),'c':np.zeros((N,1,O),np.float32)}
    opt=Adam(p,.012)
    for step in range(450):
        x=normal(r,(N,48,D)); y=truth(x); h=np.tanh(x@p['w']+p['b']); yh=h@p['v']+p['c']; dy=(yh-y)*2/(48*O); dh=(dy@p['v'].transpose(0,2,1))*(1-h*h)
        opt.step({'w':x.transpose(0,2,1)@dh,'b':dh.sum(1,keepdims=True),'v':h.transpose(0,2,1)@dy,'c':dy.sum(1,keepdims=True)})
    xval=normal(r,(N,128,D)); yy=truth(xval); pred=np.tanh(xval@p['w']+p['b'])@p['v']+p['c']; err=np.mean((pred-yy)**2,axis=(1,2))/np.mean((yy-yy.mean(axis=1,keepdims=True))**2,axis=(1,2))
    t=np.concatenate([p['w'].transpose(0,2,1),p['b'].transpose(0,2,1),p['v'],np.repeat(p['c'],H,axis=1)],axis=-1)
    train=(fam<18)&(seed<4); seen=(fam<18)&(seed>=4); novel=fam>=18
    return t,fam,seed,train,seen,novel,p,err

def init(r):
    return {'a':normal(r,(H*TOKEN,96),1/np.sqrt(H*TOKEN)), 'b':np.zeros(96,np.float32),'g':normal(r,(96,H*L),.10),'h':np.zeros(H*L,np.float32),'local':normal(r,(TOKEN,L),.32),'l':np.zeros(L,np.float32),'pred':np.eye(L,dtype=np.float32)+normal(r,(L,L),.02),'pb':np.zeros(L,np.float32),'rec':normal(r,(L,TOKEN),.2),'rb':np.zeros(TOKEN,np.float32)}
def encode(p,x):
    flat=x.reshape(len(x),-1); a=np.tanh(flat@p['a']+p['b']); z=np.tanh((a@p['g']+p['h']).reshape(-1,H,L)+x@p['local']+p['l']); return z,(flat,a,x)
def back(p,z,cache,dz):
    flat,a,x=cache; d=dz*(1-z*z); df=d.reshape(len(z),-1); da=(df@p['g'].T)*(1-a*a)
    return {'a':flat.T@da,'b':da.sum(0),'g':a.T@df,'h':df.sum(0),'local':x.reshape(-1,TOKEN).T@d.reshape(-1,L),'l':d.sum((0,1))}
def perm(r,n): return np.argsort(r.random((n,H)),axis=1)
def order(x,p): return np.take_along_axis(x,p[:,:,None],axis=1)
def stdgrad(x,axis,threshold):
    # hinge std over examples, featurewise; retain differentiable diversity within/between teachers
    centered=x-x.mean(axis=axis,keepdims=True); sd=np.sqrt((centered**2).mean(axis=axis,keepdims=True)+1e-5); count=np.prod([x.shape[i] for i in axis]); grad=-centered/sd*(sd<threshold)/(count*sd.size); return float(np.maximum(threshold-sd,0).mean()),grad

def train_encoder(arm,seed,t,steps):
    r=rng(seed); p=init(r); ema={k:v.copy() for k,v in p.items()}; opt=Adam(p,.0015)
    cross=arm.startswith('cross') or arm=='wrong'; masked=arm.endswith('masked'); hist=[]; reconstruct=arm in ('ae','cross_anchor')
    for step in range(steps):
        idx=r.integers(len(t),size=64); batch=t[idx]; ps=perm(r,64); pt=perm(r,64); pt=pt if cross else ps
        source=order(batch,ps); target=order(batch,pt); match=np.take_along_axis(np.argsort(pt,axis=1),ps,axis=1)
        # all-site targets; only the student view is masked where applicable
        mask=perm(r,64)[:,:H//2];
        if masked: source[np.arange(64)[:,None],mask]=0
        z,cache=encode(p,source); tar,_=encode(ema,target); tar=order(tar,match if arm!='wrong' else perm(r,64)); pred=z@p['pred']+p['pb']; delta=pred-tar; d=2*delta/delta.size
        dz=d@p['pred'].T if arm!='ae' else np.zeros_like(z)
        rec_delta=z@p['rec']+p['rb']-order(batch,ps); dr=2*rec_delta/rec_delta.size*(1.0 if arm=='ae' else .5) if reconstruct else np.zeros_like(rec_delta)
        dz+=dr@p['rec'].T
        v1,g1=stdgrad(z,(0,1),.38); v2,g2=stdgrad(z.mean(1),(0,),.15)
        if arm!='ae': dz+=.5*g1+g2[:,None,:]/H
        grad=back(p,z,cache,dz); grad.update({'pred':z.reshape(-1,L).T@d.reshape(-1,L),'pb':d.sum((0,1)),'rec':z.reshape(-1,L).T@dr.reshape(-1,TOKEN),'rb':dr.sum((0,1))}); opt.step(grad)
        for k in p: ema[k]*=.99; ema[k]+=.01*p[k]
        if step%100==0 or step==steps-1: hist.append([step,float(np.mean(delta**2)),v1,v2])
    return p,hist

def features(z): return np.concatenate([z.mean(1), z.std(1)],axis=1)
def normfit(x):
    m=x.mean(0); s=x.std(0)+1e-4; return lambda y:(y-m)/s

def cosine(a,b):
    return (a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-9))@(b/np.maximum(np.linalg.norm(b,axis=1,keepdims=True),1e-9)).T

def retrieval(z1,z2,fam):
    sim=cosine(z1,z2); ids=np.arange(len(z1)); own=float((sim.argmax(1)==ids).mean()); sim[ids,ids]=-np.inf; same=float((fam[sim.argmax(1)]==fam).mean()); return own,same

def teacher_outputs(p,x):
    return np.tanh(x[None]@p['w']+p['b'])@p['v']+p['c']
def ridge(A,B,alpha): return np.linalg.solve(A.T@A+alpha*np.eye(A.shape[1]),A.T@B)

def evaluate(feat, t, fam,train,seen,novel,p,seed):
    r=rng(771); n=len(t); # independent random permutations, shared across all arms
    views=[order(t,perm(r,n)) for _ in range(6)]; Z=np.stack([feat(v) for v in views]); nf=normfit(Z[:4,train].reshape(-1,Z.shape[-1])); Z=nf(Z); N=Z.shape[-1]; result={}
    for label,subset in [('seen',seen),('novel',novel)]:
        own,same=retrieval(Z[4,subset],Z[5,subset],fam[subset]); result[label]={'copy_top1':own,'family_top1_excluding_copy':same,'code_rms_change':float(np.sqrt(mse(Z[4,subset],Z[5,subset])))}
    # independent frozen code -> coefficients of a fixed nonlinear basis; train on support queries only.
    # Random features chosen without teacher information. Identical held-out query inputs across arms.
    x0=normal(r,(256,D)); x1=normal(r,(256,D)); xedit=x1.copy(); xedit[:,0]+=1.25
    W=normal(r,(D,128),.7); b=normal(r,(128,),.6)
    def phi(x):return np.column_stack([np.ones(len(x)),x,np.tanh(x@W+b)])
    P0,P1,Pe=phi(x0),phi(x1),phi(xedit); Y0,Y1,Ye=[teacher_outputs(p,x) for x in (x0,x1,xedit)]; coeff=np.stack([ridge(P0,y,.01) for y in Y0]);
    # fit ridge conditional readout with linear + fixed random nonlinear code features, trained on train teachers only
    U=normal(r,(N,48),.5/np.sqrt(N)); rb=normal(r,(48,),.4)
    def psi(z):return np.column_stack([np.ones(len(z)),z,np.tanh(z@U+rb)])
    ztr=Z[:4,train].reshape(-1,N); ct=np.tile(coeff[train].reshape(train.sum(),-1),(4,1)); M=ridge(psi(ztr),ct,1.)
    predcoef=(psi(Z[4])@M).reshape(n,P0.shape[1],O); yh=P1[None]@predcoef; yhe=Pe[None]@predcoef
    for label,subset in [('seen',seen),('novel',novel)]:
        yt=Y1[subset]; d=Ye[subset]-yt; result[label]['output_nmse']=mse(yh[subset],yt)/float(np.mean((yt-Y0[train].mean((0,1)))**2)); result[label]['edit_nmse']=mse((yhe-yh)[subset],d)/float(np.mean(d**2));
    # independent code rank after mean centering, and bare token consistency separately outside this function
    s=np.linalg.svd(Z[4]-Z[4].mean(0),compute_uv=False); q=s*s/(np.sum(s*s)+1e-12); result['effective_rank']=float(np.exp(-np.sum(q*np.log(q+1e-12))))
    return result

def token_eval(enc,t,raw,train,seen,novel,p):
    # Predictor-free, same token decoder architecture for every arm. The decoder is fitted
    # on standardized weights of the training teachers, not test teachers.
    r=rng(835); n=len(t); rows=[]; targets=[]
    for _ in range(4):
        tr=order(t[train],perm(r,int(train.sum()))); rows.append(enc(tr).reshape(-1,L)); targets.append(tr.reshape(-1,TOKEN))
    Z=np.concatenate(rows); y=np.concatenate(targets); norm=normfit(Z); Z=norm(Z); R=normal(r,(L,64),.7/np.sqrt(L)); b=normal(r,(64,),.5)
    def psi(z): return np.column_stack([np.ones(len(z)),z,np.tanh(z@R+b)])
    M=ridge(psi(Z),y,.2); pp=perm(r,n); xt=order(t,pp); z=enc(xt); rec=(psi(norm(z.reshape(-1,L)))@M).reshape(n,H,TOKEN)
    std=raw[train].reshape(-1,TOKEN).std(0)+1e-4; mean=raw[train].reshape(-1,TOKEN).mean(0); rec=rec*std+mean; actual=order(raw,pp)
    # Decode all token parameters; average redundant readout bias estimates.
    def forward(v,x,ablate=False):
        h=np.tanh(x[None]@v[:,:,:D].transpose(0,2,1)+v[:,:,D][:,None,:]);
        if ablate: h[:,:,0]=0
        return h@v[:,:,D+1:D+1+O]+v[:,:,D+1+O:].mean(1)[:,None,:]
    x=normal(r,(256,D)); xe=x.copy(); xe[:,0]+=1.25; y,yh=forward(actual,x),forward(rec,x); ye,yhe=forward(actual,xe),forward(rec,xe); ya,yha=forward(actual,x,True),forward(rec,x,True)
    assert mse(y,teacher_outputs(p,x))<1e-10
    res={}
    for name,subset in [('seen',seen),('novel',novel)]:
        dy=(ye-y)[subset]; da=(ya-y)[subset]; yt=y[subset]; res[name]={'output_nmse':mse(yh[subset],yt)/float(np.mean(yt**2)),'edit_nmse':mse((yhe-yh)[subset],dy)/float(np.mean(dy**2)),'ablation_effect_nmse':mse((yha-yh)[subset],da)/float(np.mean(da**2)), 'weight_nmse':mse(rec[subset],actual[subset])/float(np.mean(actual[subset]**2))}
    return res

def main():
    a=argparse.ArgumentParser(); a.add_argument('--steps',type=int,default=900); a.add_argument('--seeds',type=int,nargs='+',default=[11,22,33]); a.add_argument('--out',default='results.json'); a.add_argument('--latent',type=int,default=8); args=a.parse_args(); global L; L=args.latent; start=time.time(); raw,fam,seed,train,seen,novel,p,err=teachers(); print('teachers',len(raw),'train/seen/novel',train.sum(),seen.sum(),novel.sum(),'teacher NMSE',np.quantile(err,[0,.5,1]),flush=True)
    normalize=normfit(raw[train].reshape(-1,TOKEN)); t=normalize(raw)
    # Verify exact symmetry on full teacher with output bias kept constant.
    pp=perm(rng(93),len(raw)); a0=normal(rng(94),(40,D)); xh=np.tanh(a0[None]@p['w']+p['b']); vv=np.take_along_axis(p['v'],pp[:,:,None],axis=1); assert np.max(np.abs(order(xh.transpose(0,2,1),pp).transpose(0,2,1)@vv+p['c']-teacher_outputs(p,a0)))<1e-5
    allres={'schema':1,'teacher_nmse_quantiles':np.quantile(err,[0,.25,.5,.75,1]).tolist(),'teacher_count':[int(train.sum()),int(seen.sum()),int(novel.sum())],'steps':args.steps,'latent':L,'runs':{}}
    def save():
        allres['elapsed_seconds']=time.time()-start; open(args.out,'w').write(json.dumps(allres,indent=2))
    def stat(v): return np.column_stack([v.mean(1),v.std(1),np.mean(v**3,axis=1),np.linalg.svd(v,compute_uv=False)])
    def canonical(v): return order(v,np.argsort(np.linalg.norm(v,axis=2),axis=1)).reshape(len(v),-1)
    for name,feat in [('moments_spectra',stat),('canonical_weights',canonical),('raw_weights',lambda x:x.reshape(len(x),-1))]:
        allres['runs'][name]=[evaluate(feat,t,fam,train,seen,novel,p,0)]; print(name,allres['runs'][name][0],flush=True); save()
    # Parameter-free / untrained, matched dimension controls.
    _,_,vt=np.linalg.svd(t[train].reshape(-1,TOKEN),full_matrices=False); proj=vt[:L].T
    for label,enc in [('token_pca',lambda x:x@proj),('local_random',lambda x:np.tanh(x@init(rng(999))['local']))]:
        rr=evaluate(lambda x:features(enc(x)),t,fam,train,seen,novel,p,0); rr['token_decoder']=token_eval(enc,t,raw,train,seen,novel,p); allres['runs'][label]=[rr]; print(label,rr,flush=True); save()
    for arm in ['same_visible','cross_visible','same_masked','cross_masked','wrong','ae','cross_anchor']:

        allres['runs'][arm]=[]
        for s in args.seeds:
            model,hist=train_encoder(arm,s,t[train],args.steps)
            res=evaluate(lambda x:features(encode(model,x)[0]),t,fam,train,seen,novel,p,s)
            r=rng(885); pp=perm(r,len(t)); z0=encode(model,t)[0]; zz=encode(model,order(t,pp))[0]; aligned=order(z0,pp); res['token_aligned_mse']=mse(aligned[~train],zz[~train]); res['token_wrong_mse']=mse(order(z0,perm(r,len(t)))[~train],zz[~train]); res['history']=hist; res['seed']=s; res['token_decoder']=token_eval(lambda x:encode(model,x)[0],t,raw,train,seen,novel,p)
            allres['runs'][arm].append(res); print(arm,s,{k:v for k,v in res.items() if k!='history'},flush=True); save()
    print('done',time.time()-start,flush=True)
if __name__=='__main__':main()
