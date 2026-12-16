"""Pinpoint observation versus state discovery versus table estimation failures.
All gold-state arms are explicitly privileged diagnostics. Fork arms add teacher queries.
"""
import torch as t,numpy as np,json,itertools
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from product import Product,data,ROOT
from product_extract import future_features,run,evaluate,ref,verify,ridge

def tab(x,y,states,k):
    counts=np.zeros((k,2,k),int);out=np.zeros((k,2,2),int)
    np.add.at(counts,(states[:,:-1].flatten(),x.flatten(),states[:,1:].flatten()),1)
    mask=y>=0;np.add.at(out,(states[:,:-1][mask],x[mask],y[mask]),1)
    tr=counts.argmax(-1);yy=out.argmax(-1)[...,None]
    for i,j in zip(*np.where(counts.sum(-1)==0)):tr[i,j]=i
    return (tr,yy,int(states[0,0])),dict(transition_coverage=float((counts.sum(-1)>0).mean()),output_coverage=float((out.sum(-1)>0).mean()),transition_consistency=float(counts.max(-1).sum()/max(1,counts.sum())),output_consistency=float(out.max(-1).sum()/max(1,out.sum())))

@t.no_grad()
def main():
    t.set_num_threads(1);rows=[];diagnostics=[]
    for rec in json.loads((ROOT/'product_teachers.json').read_text()):
        seed=rec['seed'];m=Product();m.load_state_dict(t.load(ROOT/f'product-{seed}.pt',weights_only=True));m.eval()
        if rec['qualification']['exact']<.99:continue
        xq,_,sq,yq=data(256,64,t.Generator().manual_seed(1400));xq,sq,yq=xq.numpy(),sq.numpy(),yq.numpy()
        for K in (4,8,16,32,64):
            for rep in range(3):
                x,q,s,y=data(K,12,t.Generator().manual_seed(7100+rep));p,h=m(x);full=(p>0).long().numpy();yp=np.full_like(full,-1);np.put_along_axis(yp,q.numpy()[...,None],np.take_along_axis(full,q.numpy()[...,None],-1),-1);x=x.numpy();h=h.numpy();s=np.concatenate([np.zeros_like(s[:,:1].numpy()),s.numpy()],1);hp=np.concatenate([np.zeros_like(h[:,:1]),h],1)
                # Each prefix state is continued with an independently chosen, fixed all-zero suffix.
                # It identifies the remainder here; can be obtained by replaying prefixes in a behavior-only API.
                forks=m(t.zeros(K*13,3,2,dtype=t.long),t.from_numpy(hp.reshape(-1,h.shape[-1]))[None])[0];fp=((forks>0).long()*t.tensor([4,2,1])[None,:,None]).sum(1).reshape(K,13,2).numpy()
                arms={}
                for arm in ('oracle_states','oracle_full','oracle_count_raw','oracle_count_future','oracle_label_probe','actual_fork_behavior'):
                    ms=[];stats=[]
                    for j,d in enumerate((3,5)):
                        if arm in ('oracle_states','oracle_full'):st=s[...,j];k=d
                        elif arm=='actual_fork_behavior':
                            _,st=np.unique(fp[...,j],return_inverse=True);st=st.reshape(K,13);k=int(st.max()+1)
                        elif arm=='oracle_label_probe':
                            # fit readout on alternating support sequences, predict other support sequence states.
                            # Crossfit to avoid treating fit memorization as evidence of readout quality.
                            st=np.zeros((K,13),int)
                            for fold in (0,1):
                                tr=np.arange(K)%2!=fold;te=~tr;z=hp[tr].reshape(-1,h.shape[-1]);w=ridge(z,np.eye(d)[s[tr,:,j].flatten()]);v=hp[te].reshape(-1,h.shape[-1]);st[te]=(np.c_[v,np.ones(len(v))]@w).argmax(1).reshape(te.sum(),13)
                            k=d
                        else:
                            z=hp if arm=='oracle_count_raw' else future_features(x,yp,h,np.arange(K),j,3);st=KMeans(d,n_init=5,random_state=seed).fit_predict(z.reshape(-1,z.shape[-1])).reshape(K,13);k=d
                        yfit=full[...,j] if arm=='oracle_full' else yp[...,j];machine,stat=tab(x[...,j],yfit,st,k);ms.append(machine);stat['state_ari']=float(adjusted_rand_score(s[...,j].flatten(),st.flatten()));stats.append(stat)
                    v=evaluate(ms,xq,yq,sq);rows.append(dict(seed=seed,K=K,rep=rep,arm=arm,stats=stats,**v));arms[arm]=round(v['exact'],3)
                print(seed,K,rep,arms,flush=True)
    (ROOT/'product_bottleneck.json').write_text(json.dumps(rows,indent=2))
if __name__=='__main__':main()
