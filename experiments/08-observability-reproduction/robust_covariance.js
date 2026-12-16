function run(){
let seed=1;const rnd=()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return(seed+.5)/4294967296},normal=()=>Math.sqrt(-2*Math.log(rnd()))*Math.cos(2*Math.PI*rnd());
const mat=(n,m,f)=>Array.from({length:n},(_,i)=>Array.from({length:m},(_,j)=>f(i,j))),dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0),tr=a=>a[0].map((_,j)=>a.map(r=>r[j])),mv=(a,x)=>a.map(r=>dot(r,x)),mm=(a,b)=>{let t=tr(b);return a.map(r=>t.map(c=>dot(r,c)))},sub=(a,b)=>a.map((x,i)=>x-b[i]),sc=(a,s)=>a.map(x=>x*s),en=a=>a.reduce((s,r)=>s+dot(r,r),0),err=(p,y)=>en(p.map((v,i)=>sub(v,y[i])))/Math.max(en(y),1e-12);
function inverse(a){let n=a.length,b=a.map((r,i)=>r.concat(Array.from({length:n},(_,j)=>+(i===j))));let ld=0;for(let i=0;i<n;i++){let z=b[i][i];if(!(z>1e-12))throw Error("non SPD "+z);ld+=Math.log(z);for(let j=i;j<2*n;j++)b[i][j]/=z;for(let j=0;j<n;j++)if(j!==i){let c=b[j][i];for(let k=i;k<2*n;k++)b[j][k]-=c*b[i][k]}}return {ai:b.map(r=>r.slice(n)),ld}}
function adam(p){let m=p.map(()=>0),v=p.map(()=>0),t=0;return(g,lr)=>{t++;for(let i=0;i<p.length;i++){m[i]=.9*m[i]+.1*g[i];v[i]=.999*v[i]+.001*g[i]*g[i];p[i]-=lr*(m[i]/(1-.9**t))/(Math.sqrt(v[i]/(1-.999**t))+1e-8)}}}
const d=4,h=10,stride=9,sample=n=>mat(n,d,()=>2*rnd()-1);
const families=[x=>[Math.tanh(2*x[0]),Math.tanh(2*x[1]),Math.tanh(2*(x[0]-x[2]))],x=>[Math.sin(3*x[0]),Math.cos(3*x[1]),Math.sin(2*(x[1]+x[3]))],x=>[x[0]*x[1],x[2]*Math.tanh(3*x[0]),x[1]*x[3]]];
function train(fam,arch){let A=mat(d,3,()=>normal()*.5),truth=x=>mv(A,families[fam](x)),X=sample(192),Y=X.map(truth),p=Array.from({length:h*stride+d},()=>normal()*.4),up=adam(p),act=arch==="tanh"?Math.tanh:x=>Math.max(0,x),der=arch==="tanh"?z=>1-z*z:z=>+(z>0);
function hidden(x){return Array.from({length:h},(_,j)=>act(dot(p.slice(j*stride,j*stride+d),x)+p[j*stride+d]))}
function fn(x){let z=hidden(x),v=p.slice(h*stride);for(let j=0;j<h;j++)for(let c=0;c<d;c++)v[c]+=z[j]*p[j*stride+d+1+c];return v}
for(let t=0;t<600;t++){let g=p.map(()=>0);for(let b=0;b<4;b++){let i=Math.floor(rnd()*X.length),x=X[i],z=hidden(x),e=sc(sub(fn(x),Y[i]),.25);for(let c=0;c<d;c++)g[h*stride+c]+=e[c];for(let j=0;j<h;j++){let o=j*stride,u=der(z[j])*dot(e,p.slice(o+d+1,o+stride));for(let k=0;k<d;k++){g[o+k]+=u*x[k];g[o+d+1+k]+=e[k]*z[j]}g[o+d]+=u}}up(g,.016)}
let q=sample(96);return{fn,quality:err(q.map(fn),q.map(truth)),fam,arch}}
function orth(){let B=[];for(let i=0;i<d;i++){let v=Array.from({length:d},()=>normal());for(let u of B)v=sub(v,sc(u,dot(u,v)));B.push(sc(v,1/Math.sqrt(dot(v,v))))}return B}
let rows=[],quality=[];
for(let s=0;s<3;s++){seed=76231+s;let W=mat(32,d,()=>normal()*1.4),b=Array.from({length:32},()=>normal()*.5),phi=x=>[1,...x,...mv(W,x).map((v,i)=>Math.tanh(v+b[i]))],D=37,anchors=sample(192),F=anchors.map(phi),T=tr(F),A=mm(T,F);A.forEach((r,i)=>r[i]+=.03);let Ai=inverse(A).ai;
let source=Array.from({length:20},(_,i)=>train(i%2,"tanh")),coef=source.flatMap(t=>tr(mm(Ai,mm(T,anchors.map(t.fn))))),cov=mat(D,D,(i,j)=>coef.reduce((v,w)=>v+w[i]*w[j],0)/coef.length),scale=anchors.reduce((s,x)=>{let f=phi(x);return s+dot(f,mv(cov,f))},0)/anchors.length;
let prior=x=>mv(cov,phi(x)),learn=(a,b)=>dot(a,b)/scale,held=[];for(let arch of ["tanh","relu"])for(let fam=0;fam<3;fam++)for(let i=0;i<3;i++)held.push(train(fam,arch));
for(let [i,t] of held.entries()){quality.push({s,i,arch:t.arch,fam:t.fam,error:t.quality});let X=sample(32),Q=sample(96),R=orth(),rotate=x=>mv(R,x),unrotate=x=>mv(tr(R),x),YQ=Q.map(t.fn);
for(let regime of ["clean","rotated","clustered","outliers"]){let q=regime==="rotated"?Q.map(rotate):Q,yq=regime==="rotated"?YQ.map(rotate):YQ,x=regime==="rotated"?X.map(rotate):regime==="clustered"?X.map(v=>[v[0],.06*v[1],.06*v[2],.06*v[3]]):X;let ys=x.map(v=>regime==="rotated"?rotate(t.fn(unrotate(v))):t.fn(v));if(regime==="outliers"){let rms=Math.sqrt(en(ys)/(ys.length*d));ys=ys.map((v,j)=>j%8===0?v.map(z=>z+2*rms*normal()):v)}
let f=x.map(phi),p=x.map(prior),qf=q.map(phi),qp=q.map(prior);
for(let n of [8,16,32]){let y=ys.slice(0,n),trainX=x.slice(0,n),Klearn=mat(n,n,(a,b)=>learn(f[a],p[b])),Qlearn=mat(q.length,n,(a,b)=>learn(qf[a],p[b])),sy=Math.max(en(y)/(n*d),1e-9),cands=[];
for(let bw of [.5,2,8]){let k=(a,b)=>Math.exp(-dot(sub(a,b),sub(a,b))/bw),G=mat(n,n,(a,b)=>k(trainX[a],trainX[b])),GQ=mat(q.length,n,(a,b)=>k(q[a],trainX[b]));for(let mix of [0,.25,.5,.75,1]){if(mix===1&&bw!==.5)continue;let K=mat(n,n,(a,b)=>(1-mix)*G[a][b]+mix*Klearn[a][b]),KQ=mat(q.length,n,(a,b)=>(1-mix)*GQ[a][b]+mix*Qlearn[a][b]);for(let l of [.003,.03,.3]){let {ai,ld}=inverse(K.map((r,i)=>r.map((v,j)=>v+(i===j?l:0)))),alpha=mm(ai,y),loo=y.map((v,j)=>sc(alpha[j],1/ai[j][j])),loss=en(loo),rob=loo.reduce((a,v)=>a+Math.log1p(dot(v,v)/sy),0),nll=n*d*Math.log(Math.max(1e-12,y.reduce((s,v,i)=>s+dot(v,alpha[i]),0)/(n*d)))+d*ld;cands.push({mix,l,bw,loss,rob,nll,alpha,K,KQ,loo})}}}
let best=(cs,key)=>cs.reduce((a,b)=>a[key]<=b[key]?a:b);let generic=best(cands.filter(c=>c.mix===0),"loss"),learned=best(cands.filter(c=>c.mix===1),"loss"),mix=best(cands,"loss"),eb=best(cands,"nll"),rob=best(cands,"rob");
for(let [method,c] of [["generic",generic],["learned",learned],["loo_mix",mix],["evidence_mix",eb],["robust_select",rob]]){let pred=mm(c.KQ,c.alpha);rows.push({s,i,arch:t.arch,fam:t.fam,regime,n,method,mix:c.mix,error:err(pred,yq)})}
let c=rob,weights=c.loo.map(v=>Math.max(0.05,Math.min(1,2*Math.sqrt(sy)/Math.max(Math.sqrt(dot(v,v)),1e-9)))),aa=inverse(c.K.map((r,i)=>r.map((v,j)=>v+(i===j?c.l/(weights[i]**2):0)))).ai;rows.push({s,i,arch:t.arch,fam:t.fam,regime,n,method:"robust_refit",mix:c.mix,error:err(mm(c.KQ,mm(aa,y)),yq)});
}
}
}
}
return{protocol:{seeds:3,source_teachers_per_seed:20,held_teachers_per_seed:18,source_arch:"tanh MLP",held_arch:["tanh","relu"],source_families:[0,1],withheld:2,dimension:4,hidden:10,source_updates:600,source_samples:192,shared_features:37,regimes:["clean","rotated","clustered","outliers"],budgets:[8,16,32],query:96},quality,rows}}
console.log(JSON.stringify(run()));
