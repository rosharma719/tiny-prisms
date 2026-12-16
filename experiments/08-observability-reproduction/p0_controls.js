function run(){
let seed=1;const rand=()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return(seed+.5)/4294967296},normal=()=>Math.sqrt(-2*Math.log(rand()))*Math.cos(2*Math.PI*rand());
const mat=(n,m,f)=>Array.from({length:n},(_,i)=>Array.from({length:m},(_,j)=>f(i,j))),dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0),tr=a=>a[0].map((_,j)=>a.map(r=>r[j])),mv=(a,x)=>a.map(r=>dot(r,x)),mm=(a,b)=>{const t=tr(b);return a.map(r=>t.map(c=>dot(r,c)))},sub=(a,b)=>a.map((x,i)=>x-b[i]),add=(a,b)=>a.map((x,i)=>x+b[i]),sc=(a,s)=>a.map(x=>x*s),en=a=>a.reduce((s,r)=>s+dot(r,r),0),nm=(a,b)=>en(a.map((r,i)=>sub(r,b[i])))/Math.max(1e-12,en(b)),eye=n=>mat(n,n,(i,j)=>+(i===j));
function orth(n,k){let q=[];while(q.length<k){let u=mat(1,n,()=>normal())[0];for(let w of q)u=sub(u,sc(w,dot(u,w)));let z=Math.sqrt(dot(u,u));if(z>1e-8)q.push(sc(u,1/z))}return tr(q)}
function inv(a){let n=a.length,b=a.map((r,i)=>r.concat(eye(n)[i]));for(let i=0;i<n;i++){let p=i;for(let j=i+1;j<n;j++)if(Math.abs(b[j][i])>Math.abs(b[p][i]))p=j;[b[i],b[p]]=[b[p],b[i]];if(Math.abs(b[i][i])<1e-12)throw Error("singular");b[i]=sc(b[i],1/b[i][i]);for(let j=0;j<n;j++)if(j!==i)b[j]=sub(b[j],sc(b[i],b[j][i]))}return b.map(r=>r.slice(n))}
function fit(x,y,l=.01){let t=tr(x),a=mm(t,x);a.forEach((r,i)=>r[i]+=l);return tr(mm(inv(a),mm(t,y)))}
function mlp(X,Y,width=32){let n=X[0].length,m=Y[0].length,W=mat(width,n,()=>normal()*.4/Math.sqrt(n)),b=Array(width).fill(0),V=mat(m,width,()=>normal()*.1),c=Array(m).fill(0);const feat=x=>add(mv(W,x),b).map(Math.tanh),predict=x=>add(mv(V,feat(x)),c);
for(let t=0;t<5000;t++){let i=Math.floor(rand()*X.length),x=X[i],h=feat(x),e=sub(add(mv(V,h),c),Y[i]),g=mv(tr(V),e).map((v,j)=>v*(1-h[j]*h[j])),lr=.025/(1+t/1800);for(let j=0;j<m;j++){for(let k=0;k<width;k++)V[j][k]-=lr*e[j]*h[k];c[j]-=lr*e[j]}for(let j=0;j<width;j++){for(let k=0;k<n;k++)W[j][k]-=lr*g[j]*x[k];b[j]-=lr*g[j]}}
return {feat:x=>[1,...feat(x)],predict}}
const ops=[x=>[x[0]+.8,x[1]-.4],x=>[1.7*x[0],.65*x[1]],x=>[x[0]+.85*x[1],x[1]],x=>[Math.tanh(x[0]),Math.tanh(1.5*x[1])]];
const pairs=Array.from({length:4},(_,i)=>Array.from({length:4},(_,j)=>[i,j])).flat().filter(([i,j])=>i!==j),hold=[[0,2],[1,3],[2,0],[3,1]],eq=(a,b)=>a.every((x,i)=>x===b[i]),train=pairs.filter(p=>!hold.some(q=>eq(p,q))),exec=(x,p)=>p.reduce((v,j)=>ops[j](v),x);
function trace(p,xs,width){let Q=orth(width,2), obs=xs.map(x=>{let z=ops[p[0]](x),y=ops[p[1]](z);return [x,z,y].map(v=>mv(Q,v))});return {obs,ends:xs.map(x=>exec(x,p))}}
const mean=a=>a[0].map((_,j)=>a.reduce((s,r)=>s+r[j],0)/a.length);
function sig(obs,t){let h=obs.map(r=>r[t]),g=obs.map(r=>r[t+1]),a=en(h)/h.length,b=en(g)/g.length,c=h.reduce((s,r,i)=>s+dot(r,g[i]),0)/h.length,d=en(h.map((r,i)=>sub(g[i],r)))/h.length,mh=mean(h),mg=mean(g),hc=h.map(r=>sub(r,mh)),gc=g.map(r=>sub(r,mg)),va=en(hc)/h.length,vb=en(gc)/g.length,vg=hc.reduce((s,r,i)=>s+dot(r,gc[i]),0)/h.length;return [Math.log((b+.01)/(a+.01)),c/(Math.sqrt(a*b)+.01),d/(a+.01),Math.log((vb+.01)/(va+.01)),vg/(Math.sqrt(va*vb)+.01),dot(sub(mg,mh),sub(mg,mh))/(a+.01),Math.log(b+.01),Math.log(a+.01)]}
let context=[],transport=[];
for(let s=0;s<5;s++){seed=1003+s;
for(let N of [1,4,16,32]){
let features=[],labels=[];
for(let p of train)for(let repeat=0;repeat<25;repeat++){let xs=mat(N,2,()=>normal()),t=trace(p,xs,repeat%2?8:12);for(let j=0;j<2;j++){features.push(sig(t.obs,j));labels.push(p[j])}}
let mu=mean(features),sd=mu.map((v,j)=>Math.sqrt(features.reduce((z,r)=>z+(r[j]-v)**2,0)/features.length)+.001),standard=x=>x.map((v,j)=>(v-mu[j])/sd[j]),sf=features.map(standard);
function classify(v){let x=standard(v);let near=sf.map((r,i)=>({i,d:dot(sub(x,r),sub(x,r))})).sort((a,b)=>a.d-b.d).slice(0,9);let votes=[0,0,0,0];for(let {i,d} of near)votes[labels[i]]+=1/(.1+d);return votes.indexOf(Math.max(...votes))}
for(let idx=0;idx<hold.length;idx++){let p=hold[idx],probe=mat(N,2,()=>normal()),query=mat(100,2,()=>normal()),t=trace(p,probe,10),wrong=trace(hold[(idx+1)%hold.length],probe,10),decode=t=>[classify(sig(t.obs,0)),classify(sig(t.obs,1))];
let pred=decode(t),endpoint=pairs.map(q=>({q,e:nm(probe.map(x=>exec(x,q)),t.ends)})).sort((a,b)=>a.e-b.e)[0].q;
for(let [method,q] of [["hidden_context",pred],["wrong_teacher",decode(wrong)],["reversed_segments",pred.slice().reverse()],["endpoint_enumeration",endpoint],["no_teacher_fixed",train[0]],["oracle",p]]){let y=query.map(x=>exec(x,p)),yh=query.map(x=>exec(x,q));context.push({s,N,task:p,method,program_exact:+eq(p,q),execution_nmse:nm(yh,y),execution_exact:yh.filter((v,i)=>dot(sub(v,y[i]),sub(v,y[i]))<1e-12).length/query.length})}
}
}
const F=x=>[Math.sin(1.4*x[0]+.3*x[1]),Math.tanh(x[1]*x[2]+.5*x[0]),Math.cos(x[2]-.8*x[0]),x[0]*x[1]+.2*x[2]],G=x=>[Math.sin(1.4*x[0]+.3*x[1]),Math.tanh(x[1]*x[2]-.7*x[0]),Math.cos(x[2]-.8*x[0]),x[0]*x[2]+.2*x[1]];
const Q=orth(8,4),source=x=>mv(Q,F(x)),edit=(x,j,v)=>x.map((a,i)=>i===j?v:a),act=(j,v)=>[+(j===0),+(j===1),+(j===2),v],raw=()=>Array.from({length:3},()=>2*rand()-1);
let sourceRows=Array.from({length:384},()=>{let x=raw(),j=Math.floor(rand()*3),v=2*rand()-1,z=edit(x,j,v);return {x,j,v,z,h:source(x),y:source(z)}});
let direct=mlp(sourceRows.map(r=>r.z),sourceRows.map(r=>r.y)),trans=mlp(sourceRows.map(r=>[...r.h,...act(r.j,r.v)]),sourceRows.map(r=>r.y));
let basis=mat(32,3,()=>normal()),bias=Array.from({length:32},()=>normal()),randomFeat=x=>[1,...add(mv(basis,x),bias).map(Math.tanh)],support=Array.from({length:128},raw),queries=Array.from({length:192},()=>{let x=raw(),j=Math.floor(rand()*3),k=(j+1+Math.floor(rand()*2))%3,v=2*rand()-1,w=2*rand()-1,z=edit(x,j,v),zz=edit(z,k,w);return{x,j,k,v,w,z,zz}});
for(let regime of ["same_function","changed_function"]){let R=orth(10,4),core=regime==="same_function"?F:G,target=x=>mv(R,core(x)),read=h=>mv(tr(R),h),decide=h=>read(h).map(v=>+(v>=0)),exact=(x,y)=>+eq(decide(x),decide(y));
for(let N of [8,16,32,64,128]){let xx=support.slice(0,N),T=xx.map(target),S=xx.map(source),aff=x=>[1,...x],fwd=fit(T.map(aff),S,.005),back=fit(S.map(aff),T,.005),fromFeat=fit(xx.map(direct.feat),T,.005),fromRandom=fit(xx.map(randomFeat),T,.005),rawfit=fit(xx.map(aff),T,.005),outFit=fit(xx.map(x=>aff(direct.predict(x))),T,.005);
for(let method of ["transport","source_pretrained_mlp","source_output_alignment","random_features","target_linear"]){let P=[],P2=[],Y=[],Y2=[],single=0,both=0;for(let q of queries){let a,b;if(method==="transport"){let h=mv(fwd,aff(target(q.x))),h1=trans.predict([...h,...act(q.j,q.v)]),h2=trans.predict([...h1,...act(q.k,q.w)]);a=mv(back,aff(h1));b=mv(back,aff(h2))}else{let f=method==="source_pretrained_mlp"?x=>mv(fromFeat,direct.feat(x)):method==="source_output_alignment"?x=>mv(outFit,aff(direct.predict(x))):method==="random_features"?x=>mv(fromRandom,randomFeat(x)):x=>mv(rawfit,aff(x));a=f(q.z);b=f(q.zz)}
let y=target(q.z),y2=target(q.zz),e=exact(a,y),e2=exact(b,y2);single+=e;both+=e*e2;P.push(a);P2.push(b);Y.push(y);Y2.push(y2)}
transport.push({s,regime,N,method,single:single/queries.length,both:both/queries.length,nmse1:nm(P,Y),nmse2:nm(P2,Y2)})}
}
}
}
return {protocol:{seeds:5,synthetic:true},context,transport}}
console.log(JSON.stringify(run(),null,2));
