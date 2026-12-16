function run(){
let seed=1;const rnd=()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return(seed+.5)/4294967296},normal=()=>Math.sqrt(-2*Math.log(rnd()))*Math.cos(2*Math.PI*rnd());
const mat=(n,m,f)=>Array.from({length:n},(_,i)=>Array.from({length:m},(_,j)=>f(i,j))),dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0),tr=a=>a[0].map((_,j)=>a.map(r=>r[j])),mv=(a,x)=>a.map(r=>dot(r,x)),mm=(a,b)=>{let t=tr(b);return a.map(r=>t.map(c=>dot(r,c)))},sub=(a,b)=>a.map((x,i)=>x-b[i]),add=(a,b)=>a.map((x,i)=>x+b[i]),sc=(a,s)=>a.map(x=>x*s),energy=a=>a.reduce((s,r)=>s+dot(r,r),0),nm=(a,b)=>energy(a.map((r,i)=>sub(r,b[i])))/Math.max(1e-12,energy(b)),eye=n=>mat(n,n,(i,j)=>+(i===j)),mean=a=>a[0].map((_,j)=>a.reduce((s,r)=>s+r[j],0)/a.length);
function orth(n,k){let q=[];while(q.length<k){let u=mat(1,n,()=>normal())[0];for(let w of q)u=sub(u,sc(w,dot(u,w)));let z=Math.sqrt(dot(u,u));if(z>1e-8)q.push(sc(u,1/z))}return tr(q)}
function inv(a){let n=a.length,b=a.map((r,i)=>r.concat(eye(n)[i]));for(let i=0;i<n;i++){let p=i;for(let j=i+1;j<n;j++)if(Math.abs(b[j][i])>Math.abs(b[p][i]))p=j;[b[i],b[p]]=[b[p],b[i]];if(Math.abs(b[i][i])<1e-13)throw Error("singular");b[i]=sc(b[i],1/b[i][i]);for(let j=0;j<n;j++)if(j!==i)b[j]=sub(b[j],sc(b[i],b[j][i]))}return b.map(r=>r.slice(n))}
function fit(x,y,l=.01){let t=tr(x),a=mm(t,x);a.forEach((r,i)=>r[i]+=l);return tr(mm(inv(a),mm(t,y)))}
function qrwhiten(rows,l=.0001){let mu=mean(rows),x=rows.map(r=>sub(r,mu)),g=mm(tr(x),x),d=g.length;g=g.map((r,i)=>r.map((v,j)=>v/x.length+(i===j?l:0)));let L=mat(d,d,()=>0);for(let i=0;i<d;i++)for(let j=0;j<=i;j++){let s=g[i][j];for(let k=0;k<j;k++)s-=L[i][k]*L[j][k];L[i][j]=i===j?Math.sqrt(Math.max(s,1e-12)):s/L[j][j]}let W=inv(L);return rows.map(r=>mv(W,r))}
const ops=[x=>[x[1],x[0],x[2]],x=>[-x[0],x[1],x[2]],x=>[x[0],x[2],x[1]],x=>[x[0],-x[1],x[2]],x=>[x[0],x[1],-x[2]],x=>[x[1],x[2],x[0]]];
const codes=Array.from({length:6},(_,i)=>Array.from({length:6},(_,j)=>[i,j])).flat();
const apply=(x,p)=>p.reduce((v,j)=>ops[j](v),x),key=p=>p.join(","),fnKey=p=>[ [1,2,3],[-2,1,4] ].map(x=>apply(x,p).join(",")).join(";"),eq=(a,b)=>a.every((x,i)=>x===b[i]);
const held=codes.filter(([i,j])=>(i+2*j)%4===0),train=codes.filter(p=>!held.some(q=>eq(p,q)));
const probe=n=>mat(n,3,()=>normal());
function traces(p,xs,mode){let Q=orth(7,3),Q2=orth(7,3),Q3=orth(7,3),M=mm(orth(7,7),mm(mat(7,7,(i,j)=>i===j?Math.pow(100,i/6):0),tr(orth(7,7))));let out=xs.map(x=>{let z=ops[p[0]](x),y=ops[p[1]](z);return [x,z,y].map((v,i)=>{let h=mv(mode==="step_rotation"?[Q,Q2,Q3][i]:Q,v);if(mode==="ill"||mode==="whitened")h=mv(M,h);if(mode==="nuisance")h=h.concat(Array.from({length:4},()=>.08*normal()));return h})});
if(mode==="whitened"){let w=qrwhiten(out.flat(),.000001);out=out.map((r,i)=>w.slice(i*3,i*3+3))}
if(mode==="shuffled"){let idx=xs.map((_,i)=>i);for(let i=idx.length-1;i>0;i--){let j=Math.floor(rnd()*(i+1));[idx[i],idx[j]]=[idx[j],idx[i]]}out=out.map((r,i)=>[r[0],out[idx[i]][1],r[2]])}return out}
function gram(a,b){let g=mm(a,tr(b)),scale=Math.sqrt(energy(a)*energy(b))+1e-10;return g.flat().map(x=>x/scale)}
function feat(t,mode){let h=[0,1,2].map(i=>t.map(r=>r[i]));return mode==="within"?[...gram(h[0],h[0]),...gram(h[1],h[1]),...gram(h[2],h[2])]:[...gram(h[0],h[1]),...gram(h[1],h[2]),...gram(h[0],h[2])]}
function softmax(x){let m=Math.max(...x),e=x.map(v=>Math.exp(v-m)),s=e.reduce((a,b)=>a+b);return e.map(v=>v/s)}
function classifier(X,Y){let n=X[0].length,W=mat(6,n,()=>normal()*.02),b=Array(6).fill(0);for(let t=0;t<4500;t++){let i=Math.floor(rnd()*X.length),x=X[i],y=Y[i],p=softmax(add(mv(W,x),b)),lr=.24/(1+t/1500);for(let j=0;j<6;j++){let e=p[j]- +(j===y);for(let k=0;k<n;k++)W[j][k]-=lr*e*x[k];b[j]-=lr*e}}return x=>{let v=add(mv(W,x),b);return v.indexOf(Math.max(...v))}}
const results=[],span=[];
for(let s=0;s<5;s++){seed=12000+s;
for(let N of [4,8]){
// Amortized per-transition classifier: features are cross-time Gram of adjacent states.
// This does not use program search on test. Training operation IDs and segment boundaries are given.
const xs=probe(N); // fixed probe tape per seed/budget for all train/test networks
function local(t,i,kind){let a=t.map(r=>r[i]),b=t.map(r=>r[i+1]);return kind==="within"?[...gram(a,a),...gram(b,b)]:gram(a,b)}
let X=[],Y=[],V=[];
for(let p of train)for(let repeat=0;repeat<20;repeat++){let t=traces(p,xs,"original");for(let i=0;i<2;i++){X.push(local(t,i,"cross"));V.push(local(t,i,"within"));Y.push(p[i])}}
let cross=classifier(X,Y),within=classifier(V,Y);
for(let p of held)for(let repeat=0;repeat<20;repeat++){
let q=probe(64),ordinary=xs.map(x=>apply(x,p)),candidate=codes.filter(c=>xs.every((x,i)=>eq(apply(x,c),ordinary[i]))),chosen=candidate[Math.floor(rnd()*candidate.length)];
let extra=probe(20),longCandidates=codes.filter(c=>extra.every(x=>eq(apply(x,c),apply(x,p)))),long=longCandidates[Math.floor(rnd()*longCandidates.length)];
function rec(method,pred){results.push({s,N,program:key(p),method,program_exact:+eq(pred,p),function_exact:+(fnKey(pred)===fnKey(p)),query_nmse:nm(q.map(x=>apply(x,pred)),q.map(x=>apply(x,p)))})}
rec("endpoint_enumeration",chosen);rec("endpoint_20",long);
let t=traces(p,xs,"original");rec("within_step_learned",t.slice(0,1).length?[within(local(t,0,"within")),within(local(t,1,"within"))]:[]);
for(let mode of ["original","ill","whitened","nuisance","step_rotation","shuffled"]){let z=mode==="original"?t:traces(p,xs,mode);rec("cross_"+mode,[cross(local(z,0,"cross")),cross(local(z,1,"cross"))])}
}
}
// Population transfer: source outputs span first 2 of 4 nonlinear features. Internal
// activations expose all 4; source feature family is fixed, target readout can lie outside source output span.
let phi=x=>[Math.sin(2*x[0]),Math.tanh(2*x[1]),Math.cos(2*x[0]*x[1]),Math.sin(2*x[2]+x[0])];
let R=orth(12,4),samples=n=>mat(n,3,()=>2*rnd()-1),source=samples(320),test=samples(256),support=samples(24);
// Feature banks fitted to source outputs/hidden via ridge on fixed nonlinear random features.
let B=mat(96,3,()=>normal()*1.4),bias=Array.from({length:96},()=>normal());
let base=x=>[1,...mv(B,x).map((v,j)=>Math.tanh(v+bias[j]))];
let Y=source.map(phi),behavior=fit(source.map(base),Y.map(v=>v.slice(0,2)),.01),activation=fit(source.map(base),Y.map(v=>mv(R,v)),.01);
for(let regime of ["in_span","out_of_span","full"]){let coeff=regime==="in_span"?[.7,-.5,0,0]:regime==="out_of_span"?[0,0,.7,-.5]:[.7,-.5,.7,-.5],target=x=>[dot(phi(x),coeff)],testY=test.map(target),supportY=support.map(target);
let methods=[["behavior",x=>[1,...mv(behavior,base(x))]],["activation",x=>[1,...mv(activation,base(x))]],["joint",x=>[1,...mv(behavior,base(x)),...mv(activation,base(x))]],["random_feature",base],["oracle",x=>[1,...phi(x)]]];
for(let [method,f] of methods){let W=fit(support.map(f),supportY,.01);span.push({s,regime,method,nmse:nm(test.map(x=>mv(W,f(x))),testY)})}
let f=x=>[1,...mv(behavior,base(x))],W=fit(support.map(f),supportY,.01),res=support.map((x,i)=>sub(supportY[i],mv(W,f(x)))),U=fit(support.map(base),res,.1);
span.push({s,regime,method:"behavior_residual",nmse:nm(test.map(x=>add(mv(W,f(x)),mv(U,base(x)))),testY)});
}
}
return {protocol:{seeds:5,held_programs:held.map(key),train_programs:train.length,scope:"synthetic controls; operator labels and segment boundaries supplied; not blind discovery"},results,span}}
console.log(JSON.stringify(run(),null,2));
