"""Second pilot: independently trained recurrent graph processors with exact hidden conjugacy.
CPU-only NumPy. The targets are nonlinear graph tasks, not the CLRS checkpoint zoo.
"""
import numpy as np, json, time, argparse
import cross_coordinate as xc
from cross_coordinate import rng, normal, Adam, mse, ridge
H,D,O,K=8,2,1,4
# Input weights, bias, output weights, repeated readout bias, outgoing recurrent row x2,
# incoming recurrent column x2. All four recurrent blocks have channel-dependent coordinates.
TOKEN=D+1+O+O+4*H
xc.H=H;xc.D=D;xc.O=O;xc.TOKEN=TOKEN
F,S=15,4

def graphs(r,B,n):
    a=(r.random((B,n,n))<.27).astype(np.float32); a=np.maximum(a,a.transpose(0,2,1)); a=np.maximum(a,np.eye(n,dtype=np.float32)); g=a/a.sum(-1,keepdims=True)
    x=normal(r,(B,n,D),.7); x[:,:,0]=np.tanh(x[:,:,0]); x[:,:,1]=0; x[np.arange(B),r.integers(n,size=B),1]=1
    return x,a,g

def targets(x,a,g):
    v=x[:,:,0:1]; s=x[:,:,1:2]; avg=[]; reach=[]; maxima=[]; minima=[]
    for _ in range(4):
        v=g@v; avg.append(v.copy()); s=np.minimum(1,a@s); reach.append(s.copy())
    v=x[:,:,0:1]; u=v.copy()
    for _ in range(4):
        v=np.where(a>0,v.transpose(0,2,1),-2).max(2,keepdims=True); u=np.where(a>0,u.transpose(0,2,1),2).min(2,keepdims=True); maxima.append(v.copy()); minima.append(u.copy())
    ys=avg+maxima[:3]+minima[:3]+[2*r-1 for r in reach[:3]]+[np.mean(np.stack(reach),axis=0)*2-1, np.tanh(2*(avg[1]-x[:,:,0:1]))]
    assert len(ys)==F
    return np.stack(ys)

def forward(p,x,g,loops=4,ablate=False,cache=False):
    # batch common graph inputs, one independent processor per first dimension
    x=np.broadcast_to(x[None],(len(p['w']),)+x.shape); h=np.zeros((*x.shape[:-1],H),np.float32); hs=[h]; gh=[]
    inp=x@p['w'][:,None]+p['b'][:,None]
    for _ in range(loops):
        m=g[None]@h; h=np.tanh(inp+h@p['a'][:,None]+m@p['n'][:,None]);
        if ablate: h[...,0]=0
        hs.append(h); gh.append(m)
    y=h@p['v'][:,None]+p['c'][:,None]
    return (y,hs,gh,x) if cache else y

def generate():
    r=rng(915); N=F*S; fam=np.repeat(np.arange(F),S); sd=np.tile(np.arange(S),F)
    p={'w':normal(r,(N,D,H),.5),'b':normal(r,(N,1,H),.1),'a':normal(r,(N,H,H),.21),'n':normal(r,(N,H,H),.24),'v':normal(r,(N,H,O),.4),'c':np.zeros((N,1,O),np.float32)}; opt=Adam(p,.009)
    for step in range(650):
        x,a,g=graphs(r,12,8); y=targets(x,a,g)[fam]; yh,hs,gh,xx=forward(p,x,g,cache=True); dy=2*(yh-y)/(12*8); dh=dy@p['v'][:,None].transpose(0,1,3,2)
        grad={k:np.zeros_like(v) for k,v in p.items()}; grad['v']=(hs[-1].transpose(0,1,3,2)@dy).sum(1); grad['c']=dy.sum((1,2))[:,None]
        for j in range(K-1,-1,-1):
            d=dh*(1-hs[j+1]**2); grad['w']+=(xx.transpose(0,1,3,2)@d).sum(1); grad['b']+=d.sum((1,2))[:,None]; grad['a']+=(hs[j].transpose(0,1,3,2)@d).sum(1); grad['n']+=(gh[j].transpose(0,1,3,2)@d).sum(1); dh=d@p['a'][:,None].transpose(0,1,3,2)+g[None].transpose(0,1,3,2)@(d@p['n'][:,None].transpose(0,1,3,2))
        opt.step(grad)
    x,a,g=graphs(r,128,8); yt=targets(x,a,g)[fam]; yh=forward(p,x,g); err=np.mean((yt-yh)**2,axis=(1,2,3))/(np.mean(yt**2,axis=(1,2,3))+1e-6)
    # Train vs holdouts: families chosen in interleaved deterministic split (not based on scores).
    novel=np.isin(fam,[2,5,8,11,14]); train=~novel&(sd<3); seen=~novel&(sd==3)
    return p,fam,train,seen,novel,err

def tokens(p):
    return np.concatenate([p['w'].transpose(0,2,1),p['b'].transpose(0,2,1),p['v'],np.repeat(p['c'],H,axis=1),p['a'],p['n'],p['a'].transpose(0,2,1),p['n'].transpose(0,2,1)],axis=2)

def change(p,q):
    ix=np.arange(len(q))[:,None,None]; rr=q[:,:,None]; cc=q[:,None,:]
    return {'w':np.take_along_axis(p['w'],cc,axis=2),'b':np.take_along_axis(p['b'],cc,axis=2),'v':np.take_along_axis(p['v'],rr,axis=1),'c':p['c'].copy(),'a':p['a'][ix,rr,cc],'n':p['n'][ix,rr,cc]}

def make_views(p,r,V): return [tokens(change(p,xc.perm(r,len(p['w'])))) for _ in range(V)]
# xc.train_encoder only permutes the rows; genuine graph transforms require conjugating the
# column-indexed subblocks too. Substitute a version using raw tokens already standardized.
def reorder(t,q):
    z=xc.order(t,q).copy(); base=D+1+O+O
    for j in range(4): z[:,:,base+j*H:base+(j+1)*H]=np.take_along_axis(z[:,:,base+j*H:base+(j+1)*H],q[:,None,:],axis=2)
    return z

def unpack(arr):
    P=D+1+O+O
    return {'w':arr[:,:,:D].transpose(0,2,1),'b':arr[:,:,D][:,None,:],'v':arr[:,:,D+1:D+1+O],'c':arr[:,:,D+1+O:P].mean(1)[:,None,:],'a':arr[:,:,P:P+H],'n':arr[:,:,P+H:P+2*H]}

def graph_grad(p,x,g,target,ablate=False):
    yh,hs,gh,xx=forward(p,x,g,ablate=ablate,cache=True); delta=yh-target; dy=2*delta/delta.size; dh=dy@p['v'][:,None].transpose(0,1,3,2); grad={k:np.zeros_like(v) for k,v in p.items()}; grad['v']=(hs[-1].transpose(0,1,3,2)@dy).sum(1); grad['c']=dy.sum((1,2))[:,None]
    for j in range(K-1,-1,-1):
        d=dh*(1-hs[j+1]**2)
        if ablate:d[...,0]=0
        grad['w']+=(xx.transpose(0,1,3,2)@d).sum(1); grad['b']+=d.sum((1,2))[:,None]; grad['a']+=(hs[j].transpose(0,1,3,2)@d).sum(1); grad['n']+=(gh[j].transpose(0,1,3,2)@d).sum(1); dh=d@p['a'][:,None].transpose(0,1,3,2)+g[None].transpose(0,1,3,2)@(d@p['n'][:,None].transpose(0,1,3,2))
    return grad

def causal_grad(r,z,p,source,mu,sd,with_edits):
    # Decode processor, execute native recurrence, supervise both natural and surgically
    # intervened outputs. No algorithm labels. Pairwise decoder is discarded at evaluation.
    P=D+1+O+O; node=z@p['node']; es=[(z@p['edge'][i])@z.transpose(0,2,1) for i in range(2)]; vals=node*sd[:P]+mu[:P]; pred={'w':vals[:,:,:D].transpose(0,2,1),'b':vals[:,:,D][:,None,:],'v':vals[:,:,D+1:D+1+O],'c':vals[:,:,D+1+O:P].mean(1)[:,None,:],'a':es[0]*sd[P]+mu[P],'n':es[1]*sd[P+H]+mu[P+H]}; actual=unpack(source*sd+mu)
    x,_,g=graphs(r,4,8); y=forward(actual,x,g); grad=graph_grad(pred,x,g,y)
    if with_edits:
        # Same hidden-channel edit in source and decoded frames, plus input perturbation.
        xx=x.copy();xx[:,:,0]=np.clip(xx[:,:,0]+.5,-1,1); aux=graph_grad(pred,xx,g,forward(actual,xx,g,ablate=True),ablate=True)
        for k in grad:grad[k]=.5*(grad[k]+aux[k])
    dn=np.concatenate([grad['w'].transpose(0,2,1),grad['b'].transpose(0,2,1),grad['v'],np.repeat(grad['c']/H,H,axis=1)],axis=-1)*sd[:P]
    ng=z.reshape(-1,z.shape[-1]).T@dn.reshape(-1,P); dz=dn@p['node'].T; eg=np.zeros_like(p['edge'])
    for e,key in enumerate(['a','n']):
        dd=grad[key]*sd[P+e*H]; mat=p['edge'][e]; eg[e]=(z.transpose(0,2,1)@dd@z).sum(0);dz+=dd@z@mat.T+dd.transpose(0,2,1)@z@mat
    return dz,ng,eg

def trainenc(arm,s,t,steps,mu,sd):
    r=rng(s); L=xc.L; p=xc.init(r); ema={k:v.copy() for k,v in p.items()}; causal='causal' in arm or 'behavior' in arm; relational=arm.endswith('relational') or causal; p['edge']=normal(r,(2,L,L),.15) if relational else np.zeros((2,L,L),np.float32); p['node']=normal(r,(L,D+1+O+O),.2) if relational else np.zeros((L,D+1+O+O),np.float32); ema={k:v.copy() for k,v in p.items()}; opt=xc.Adam(p,.0015); cross=arm.startswith('cross') or arm=='wrong'; reconstruct=arm in ('ae','cross_anchor')
    for step in range(steps):
        ix=r.integers(len(t),size=48); b=t[ix]; q=xc.perm(r,48); qt=xc.perm(r,48); qt=qt if cross else q; source=reorder(b,q); target=reorder(b,qt); match=np.take_along_axis(np.argsort(qt,axis=1),q,axis=1)
        z,cache=xc.encode(p,source); tar,_=xc.encode(ema,target); tar=xc.order(tar,match if arm!='wrong' else xc.perm(r,48)); pred=z@p['pred']+p['pb']; d=2*(pred-tar)/pred.size; dz=d@p['pred'].T if arm not in ('ae','ae_relational','ae_causal','ae_behavior') else np.zeros_like(z)
        dr=2*(z@p['rec']+p['rb']-source)/source.size*(1. if arm=='ae' else .5) if reconstruct else np.zeros_like(source); dz+=dr@p['rec'].T
        _,g1=xc.stdgrad(z,(0,1),.38); _,g2=xc.stdgrad(z.mean(1),(0,),.15)
        if arm not in ('ae','ae_relational','ae_causal','ae_behavior'): dz+=.5*g1+g2[:,None,:]/H
        eg=np.zeros_like(p['edge']); ng=np.zeros_like(p['node']);
        if relational:
            P=D+1+O+O; dn=2*(z@p['node']-source[:,:,:P])/(len(z)*H*P); ng=z.reshape(-1,L).T@dn.reshape(-1,P); dz+=dn@p['node'].T
            for e in range(2):
                mat=p['edge'][e]; pred_edge=(z@mat)@z.transpose(0,2,1); dd=(pred_edge-source[:,:,P+e*H:P+(e+1)*H])/(len(z)*H*H); eg[e]=(z.transpose(0,2,1)@dd@z).sum(0); dz+=dd@z@mat.T+dd.transpose(0,2,1)@z@mat
        if causal:
            cd,cn,ce=causal_grad(r,z,p,source,mu,sd,'causal' in arm); dz+=cd; ng+=cn; eg+=ce
        grad=xc.back(p,z,cache,dz); grad.update({'pred':z.reshape(-1,L).T@d.reshape(-1,L),'pb':d.sum((0,1)),'rec':z.reshape(-1,L).T@dr.reshape(-1,TOKEN),'rb':dr.sum((0,1)),'edge':eg,'node':ng}); opt.step(grad)
        for k in p: ema[k]*=.99; ema[k]+=.01*p[k]
    return p

def eval_model(enc,t,p,fam,train,seen,novel,norm_mean,norm_sd):
    r=rng(835); N=len(t); L=xc.L; views=[reorder(t,xc.perm(r,N)) for _ in range(4)]; Z=np.stack([enc(v) for v in views]); Fz=np.stack([xc.features(z) for z in Z]); norm=xc.normfit(Fz[:3,train].reshape(-1,2*L)); Fz=norm(Fz); P=D+1+O+O
    res={}; tt=views[3]; z=Z[3]; q=xc.perm(r,N); zz=enc(reorder(tt,q)); res['token_aligned_mse']=mse(xc.order(z,q)[~train],zz[~train]); res['token_wrong_mse']=mse(xc.order(z,xc.perm(r,N))[~train],zz[~train])
    # independent pairwise shared readout of directed recurrent edges from two latent tokens.
    # Node parameters use a separate code-only decoder, no test fitting.
    r0=rng(19); nodeW=normal(r0,(L,48),.7/np.sqrt(L)); edgeW=normal(r0,(3*L,64),.5/np.sqrt(L)); nBias=normal(r0,(48,),.4); eBias=normal(r0,(64,),.4)
    def nodepsi(z): return np.concatenate([np.ones((*z.shape[:-1],1)),z,np.tanh(z@nodeW+nBias)],axis=-1)
    def edgepsi(z):
        a=np.broadcast_to(z[:,:,None,:],(len(z),H,H,L)); b=np.broadcast_to(z[:,None,:,:],a.shape); f=np.concatenate([a,b,a*b],axis=-1); return np.concatenate([np.ones((*f.shape[:-1],1)),f,np.tanh(f@edgeW+eBias)],axis=-1)
    zn=np.concatenate([Z[i,train] for i in range(3)]); v=np.concatenate([views[i][train] for i in range(3)]); phi=nodepsi(zn).reshape(-1,1+L+48); ndec=ridge(phi,v[:,:,:P].reshape(-1,P),.3); es=edgepsi(zn).reshape(-1,1+3*L+64); ey=np.stack([v[:,:,P:P+H],v[:,:,P+H:P+2*H]],axis=-1); edec=ridge(es,ey.reshape(-1,2),.3)
    node=nodepsi(z)@ndec; edge=edgepsi(z)@edec; vals=node*norm_sd[:P]+norm_mean[:P]; ea=edge[:,:,:,0]*norm_sd[P]+norm_mean[P]; en=edge[:,:,:,1]*norm_sd[P+H]+norm_mean[P+H]
    pred={'w':vals[:,:,:D].transpose(0,2,1),'b':vals[:,:,D][:,None,:],'v':vals[:,:,D+1:D+1+O],'c':vals[:,:,D+1+O:P].mean(1)[:,None,:],'a':ea,'n':en}
    actual=tt*norm_sd+norm_mean
    orig={'w':actual[:,:,:D].transpose(0,2,1),'b':actual[:,:,D][:,None,:],'v':actual[:,:,D+1:D+1+O],'c':actual[:,:,D+1+O:P].mean(1)[:,None,:],'a':actual[:,:,P:P+H],'n':actual[:,:,P+H:P+2*H]}
    x,a,g=graphs(r,64,8); y=forward(orig,x,g); assert mse(y,forward(p,x,g))<1e-10; yh=forward(pred,x,g); x2=x.copy(); x2[:,:,0]=np.clip(x2[:,:,0]+.45,-1,1); ye=forward(orig,x2,g); yhe=forward(pred,x2,g); ya=forward(orig,x,g,ablate=True); yha=forward(pred,x,g,ablate=True); x8,_,g8=graphs(r,64,16); y8=forward(orig,x8,g8,loops=8); yh8=forward(pred,x8,g8,loops=8)
    for label,sub in [('seen',seen),('novel',novel)]:
        own,same=xc.retrieval(Fz[2,sub],Fz[3,sub],fam[sub]); d=(ye-y)[sub]; d2=(ya-y)[sub]; res[label]={'copy_top1':own,'family_top1':same,'output_nmse':mse(yh[sub],y[sub])/float(np.mean(y[sub]**2)),'edit_nmse':mse((yhe-yh)[sub],d)/float(np.mean(d*d)+1e-9),'ablation_nmse':mse((yha-yh)[sub],d2)/float(np.mean(d2*d2)+1e-9),'rollout8_size16_nmse':mse(yh8[sub],y8[sub])/float(np.mean(y8[sub]**2))}
    return res

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--steps',type=int,default=1100);ap.add_argument('--latent',type=int,default=8);ap.add_argument('--out',default='graph_results.json');ap.add_argument('--arms',nargs='+',default=['same_visible','cross_visible','wrong','ae','cross_anchor','same_relational','cross_relational','ae_relational']);args=ap.parse_args();xc.L=args.latent; st=time.time(); p,fam,train,seen,novel,err=generate(); raw=tokens(p); P=D+1+O+O; mu=raw[train].reshape(-1,TOKEN).mean(0); sd=raw[train].reshape(-1,TOKEN).std(0)+1e-4
    # A shared mean/std within each coordinate-dependent block commutes with every permutation.
    for i in range(4):
        a=P+i*H; v=raw[train,:,a:a+H]; mu[a:a+H]=v.mean();sd[a:a+H]=v.std()+1e-4
    t=(raw-mu)/sd; q=xc.perm(rng(9),len(t));assert np.max(np.abs(reorder(t,q)-(tokens(change(p,q))-mu)/sd))<1e-6
    print('teachers',len(t),'error median',np.median(err),'family errors',np.mean(err.reshape(F,S),axis=1),flush=True)
    res={'latent':xc.L,'steps':args.steps,'teacher_errors':err.tolist(),'teacher_counts':[int(train.sum()),int(seen.sum()),int(novel.sum())],'runs':{}}
    def save():res['elapsed']=time.time()-st;open(args.out,'w').write(json.dumps(res,indent=2))
    _,_,vt=np.linalg.svd(t[train].reshape(-1,TOKEN),full_matrices=False); proj=vt[:xc.L].T; res['runs']['token_pca']=[eval_model(lambda x:x@proj,t,p,fam,train,seen,novel,mu,sd)];print('pca',res['runs']['token_pca'],flush=True);save()
    # deterministic handcrafted invariant per-unit summaries, matching bottleneck size
    def invariant(x):
        a=x[:,:,P:].reshape(len(x),H,4,H); return np.concatenate([x[:,:,:P],a.mean(-1),a.std(-1),a.max(-1),a.min(-1)],-1)
    _,_,vt=np.linalg.svd(invariant(t[train]).reshape(-1,invariant(t[train]).shape[-1]),full_matrices=False);proj2=vt[:xc.L].T
    res['runs']['invariant_pca']=[eval_model(lambda x:invariant(x)@proj2,t,p,fam,train,seen,novel,mu,sd)];print('inv_pca',res['runs']['invariant_pca'],flush=True);save()
    for arm in args.arms:
        res['runs'][arm]=[]
        for s in [11,22,33]:
            model=trainenc(arm,s,t[train],args.steps,mu,sd); v=eval_model(lambda x:xc.encode(model,x)[0],t,p,fam,train,seen,novel,mu,sd);v['seed']=s;res['runs'][arm].append(v);print(arm,s,v,flush=True);save()
    print('done',time.time()-st,flush=True)
if __name__=='__main__':main()
