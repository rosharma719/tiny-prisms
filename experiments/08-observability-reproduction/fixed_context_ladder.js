function run(){
let seed=1;const rnd=()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return(seed+.5)/4294967296},normal=()=>Math.sqrt(-2*Math.log(rnd()))*Math.cos(2*Math.PI*rnd());
const mat=(n,m,f)=>Array.from({length:n},(_,i)=>Array.from({length:m},(_,j)=>f(i,j))),dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0),tr=a=>a[0].map((_,j)=>a.map(r=>r[j])),mv=(a,x)=>a.map(r=>dot(r,x)),mm=(a,b)=>{let t=tr(b);return a.map(r=>t.map(c=>dot(r,c)))},sub=(a,b)=>a.map((x,i)=>x-b[i]),add=(a,b)=>a.map((x,i)=>x+b[i]),sc=(a,s)=>a.map(x=>x*s),en=a=>a.reduce((s,r)=>s+dot(r,r),0),err=(p,y)=>en(p.map((v,i)=>sub(v,y[i])))/Math.max(en(y),1e-12),unit=v=>sc(v,1/Math.max(Math.sqrt(dot(v,v)),1e-15));
function inv(a){let n=a.length,b=a.map((r,i)=>r.concat(Array.from({length:n},(_,j)=>+(i===j))));for(let i=0;i<n;i++){let p=i;for(let j=i+1;j<n;j++)if(Math.abs(b[j][i])>Math.abs(b[p][i]))p=j;[b[i],b[p]]=[b[p],b[i]];let z=b[i][i];if(Math.abs(z)<1e-13)throw Error("singular");for(let j=0;j<2*n;j++)b[i][j]/=z;for(let j=0;j<n;j++)if(j!==i){let c=b[j][i];for(let k=0;k<2*n;k++)b[j][k]-=c*b[i][k]}}return b.map(r=>r.slice(n))}
function ridge(X,Y,l=.03,prior=null){let T=tr(X),A=mm(T,X),B=mm(T,Y);A.forEach((r,i)=>{r[i]+=l;if(prior)B[i]=add(B[i],sc(prior[i],l))});return mm(inv(A),B)}
function eig(C,k){let B=[];for(let j=0;j<k;j++){let v=unit(Array.from({length:C.length},()=>normal()));for(let t=0;t<80;t++){v=mv(C,v);for(let u of B)v=sub(v,sc(u,dot(u,v)));v=unit(v)}B.push(v)}return B}
function adam(p){let m=p.map(()=>0),v=p.map(()=>0),t=0;return(g,lr)=>{t++;for(let i=0;i<p.length;i++){m[i]=.9*m[i]+.1*g[i];v[i]=.999*v[i]+.001*g[i]*g[i];p[i]-=lr*(m[i]/(1-.9**t))/(Math.sqrt(v[i]/(1-.999**t))+1e-8)}}}
const d=4,h=12,stride=9,sample=n=>mat(n,d,()=>2*rnd()-1);
const families=[x=>[Math.tanh(2*x[0]),Math.tanh(2*x[1]),Math.tanh(2*(x[0]-x[2]))],x=>[Math.sin(3*x[0]),Math.cos(3*x[1]),Math.sin(2*(x[1]+x[3]))],x=>[x[0]*x[1],x[2]*Math.tanh(3*x[0]),x[1]*x[3]]];
function train(fam,arch){let A=mat(d,3,()=>normal()*.5),truth=x=>mv(A,families[fam](x)),X=sample(192),Y=X.map(truth),p=Array.from({length:h*stride+d},()=>normal()*.4),up=adam(p),act=arch==="tanh"?Math.tanh:x=>Math.max(0,x),der=arch==="tanh"?z=>1-z*z:z=>+(z>0);
function hidden(x){return Array.from({length:h},(_,j)=>act(dot(p.slice(j*stride,j*stride+d),x)+p[j*stride+d]))}
function partial(x,ids){let z=hidden(x),v=p.slice(h*stride);for(let j of ids)for(let c=0;c<d;c++)v[c]+=z[j]*p[j*stride+d+1+c];return v}
let ids=Array.from({length:h},(_,i)=>i),fn=x=>partial(x,ids);
for(let t=0;t<650;t++){let g=p.map(()=>0);for(let b=0;b<4;b++){let i=Math.floor(rnd()*X.length),x=X[i],z=hidden(x),e=sc(sub(fn(x),Y[i]),.25);for(let c=0;c<d;c++)g[h*stride+c]+=e[c];for(let j=0;j<h;j++){let o=j*stride,u=der(z[j])*dot(e,p.slice(o+d+1,o+stride));for(let k=0;k<d;k++){g[o+k]+=u*x[k];g[o+d+1+k]+=e[k]*z[j]}g[o+d]+=u}}up(g,.016)}
let q=sample(64),mag=ids.slice().sort((a,b)=>dot(p.slice(b*stride,b*stride+stride),p.slice(b*stride,b*stride+stride))-dot(p.slice(a*stride,a*stride+stride),p.slice(a*stride,a*stride+stride)));return{fn,part:x=>partial(x,mag.slice(0,4)),quality:err(q.map(fn),q.map(truth)),fam,arch}}
let rows=[],quality=[];
for(let s=0;s<3;s++){seed=44521+s;let W=mat(24,d,()=>normal()*1.5),b=Array.from({length:24},()=>normal()*.4),feature=x=>[1,...x,...mv(W,x).map((v,j)=>Math.tanh(v+b[j]))],D=29;
let source=Array.from({length:16},(_,i)=>train(i%2,"tanh")),anchors=sample(192),F=anchors.map(feature),ws=source.flatMap(t=>tr(ridge(F,anchors.map(t.fn),.03))),C=mat(D,D,(i,j)=>ws.reduce((v,w)=>v+w[i]*w[j],0)/ws.length),B=eig(C,16);
let held=[];for(let arch of ["tanh","relu"])for(let fam=0;fam<3;fam++)for(let j=0;j<3;j++)held.push(train(fam,arch));
for(let [i,t] of held.entries()){quality.push({s,i,arch:t.arch,fam:t.fam,error:t.quality});let x=sample(64),q=sample(96),y=x.map(t.fn),yq=q.map(t.fn),full=sample(256),fullY=full.map(t.fn),partY=anchors.map(t.part);
for(let rank of [4,8,16]){let f=x=>mv(B.slice(0,rank),feature(x)),xf=x.map(f),qf=q.map(f),pf=anchors.map(f),predict=c=>qf.map(v=>mv(tr(c),v)),oracle=ridge(full.map(f),fullY,.0001),weight=ridge(pf,partY,.03);rows.push({s,i,arch:t.arch,fam:t.fam,rank,budget:0,method:"oracle",context_words:rank*d,error:err(predict(oracle),yq)},{s,i,arch:t.arch,fam:t.fam,rank,budget:0,method:"weight_only",context_words:rank*d,error:err(predict(weight),yq)},{s,i,arch:t.arch,fam:t.fam,rank,budget:0,method:"partial_native",context_words:42,error:err(q.map(t.part),yq)});
for(let budget of [16,32,64]){let n=Math.floor((budget*d-42)/d),bs=xf.slice(0,budget),ys=y.slice(0,budget),pr=xf.slice(0,n),py=y.slice(0,n);
function tuned(X,Y,prior){let best=null;for(let l of [.003,.03,.3,3]){let loss=0;for(let fold=0;fold<4;fold++){let ix=X.map((_,j)=>j).filter(j=>j%4!==fold),iq=X.map((_,j)=>j).filter(j=>j%4===fold),c=ridge(ix.map(j=>X[j]),ix.map(j=>Y[j]),l,prior);loss+=en(iq.map(j=>sub(mv(tr(c),X[j]),Y[j])))}if(!best||loss<best.loss)best={loss,l}}return ridge(X,Y,best.l,prior)}
let behavior=tuned(bs,ys,null),same=tuned(pr,py,null),ref=tuned(pr,py,weight);
for(let [method,c] of [["behavior",behavior],["behavior_same_outputs",same],["weight_refined",ref]])rows.push({s,i,arch:t.arch,fam:t.fam,rank,budget,method,context_words:rank*d,error:err(predict(c),yq)});
}
}
}
}
return{protocol:{seeds:3,source_tanh_teachers:16,held_teachers_per_seed:18,source_families:[0,1],held_family:2,shared_random_features:29,context_ranks:[4,8,16],scope:"fixed learned linear decoder; deterministic partial-weight-to-context projection, no neural weight encoder"},quality,rows}}
console.log(JSON.stringify(run()));
