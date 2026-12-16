function run(){
let seed=1;const rnd=()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return(seed+.5)/4294967296},nrm=()=>Math.sqrt(-2*Math.log(rnd()))*Math.cos(2*Math.PI*rnd());
const mat=(n,m,f)=>Array.from({length:n},(_,i)=>Array.from({length:m},(_,j)=>f(i,j))),dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0),tr=a=>a[0].map((_,j)=>a.map(r=>r[j])),mv=(a,x)=>a.map(r=>dot(r,x)),mm=(a,b)=>{let t=tr(b);return a.map(r=>t.map(c=>dot(r,c)))},sub=(a,b)=>a.map((x,i)=>x-b[i]),en=a=>a.reduce((s,r)=>s+dot(r,r),0),eye=n=>mat(n,n,(i,j)=>+(i===j));
function inv(a){let n=a.length,b=a.map((r,i)=>r.concat(eye(n)[i]));for(let i=0;i<n;i++){let p=i;for(let j=i+1;j<n;j++)if(Math.abs(b[j][i])>Math.abs(b[p][i]))p=j;[b[i],b[p]]=[b[p],b[i]];let z=b[i][i];for(let j=0;j<2*n;j++)b[i][j]/=z;for(let j=0;j<n;j++)if(j!==i){let c=b[j][i];for(let k=0;k<2*n;k++)b[j][k]-=c*b[i][k]}}return b.map(r=>r.slice(n))}
const ridge=(x,y,l)=>{let t=tr(x),a=mm(t,x);a.forEach((r,i)=>r[i]+=l);return mv(inv(a),mv(t,y))};
const kernel=(x,y)=>Math.exp(-dot(sub(x,y),sub(x,y))/.65);
function predict(x,y,q,k,l){let a=mat(x.length,x.length,(i,j)=>k(x[i],x[j])+(i===j?l:0)),alpha=mv(inv(a),y);return q.map(v=>dot(x.map(u=>k(v,u)),alpha))}
function fitLOO(x,y,k,l){let a=mat(x.length,x.length,(i,j)=>k(x[i],x[j])+(i===j?l:0)),ai=inv(a),alpha=mv(ai,y);return y.map((v,i)=>v-alpha[i]/ai[i][i])}
function eig(A,k){let a=A.map(r=>r.slice()),out=[];for(let j=0;j<k;j++){let v=Array.from({length:a.length},()=>nrm());for(let t=0;t<80;t++){v=mv(a,v);let z=Math.sqrt(dot(v,v));v=v.map(x=>x/Math.max(z,1e-15))}let l=dot(v,mv(a,v));out.push(v);for(let u=0;u<a.length;u++)for(let w=0;w<a.length;w++)a[u][w]-=l*v[u]*v[w]}return out}
const phi=x=>[Math.sin(2*x[0]),Math.sin(2*x[1]),x[0]*x[1],Math.cos(2*(x[0]+x[1]))],alt=x=>[Math.cos(3*x[0]),Math.cos(3*x[1]),Math.sin(3*(x[0]-x[1])),x[0]**2-x[1]**2];
const sample=n=>mat(n,2,()=>2*rnd()-1);
let rows=[];
for(let s=0;s<5;s++){seed=3317+s;let W=mat(24,2,()=>2*nrm()),b=Array.from({length:24},()=>nrm()),feature=x=>[1,...mv(W,x).map((v,i)=>Math.tanh(v+b[i]))],coef=mat(64,4,()=>nrm()),source=sample(2048),held=Array.from({length:8},()=>({a:Array.from({length:4},()=>nrm()),x:sample(64),q:sample(128)}));
for(let count of [4,16,64]){
let n=2048/count,banks={behavior:[],trajectory:[],early:[]};
for(let i=0;i<count;i++){let x=source.slice(i*n,(i+1)*n),f=x.map(feature),p=x.map(phi),a=coef[i],y=p.map(v=>dot(a,v));
banks.behavior.push(ridge(f,y,.05));
let normalized=a.map(v=>v/Math.sqrt(dot(a,a))); // trajectory channels expose intermediate nonlinear components; no feature labels used downstream
for(let j=0;j<4;j++)banks.trajectory.push(ridge(f,p.map(v=>normalized[j]*v[j]),.05));
for(let j=0;j<4;j++)banks.early.push(ridge(f,p.map(v=>dot(a.slice(0,j+1),v.slice(0,j+1))),.05));
}
let kernels={};for(let [m,bs] of Object.entries(banks)){let d=bs[0].length,A=mat(d,d,(i,j)=>bs.reduce((v,r)=>v+r[i]*r[j],0)/bs.length),U=eig(A,4),p=x=>mv(U,feature(x));let cal=source.slice(0,128).map(p),scale=cal.reduce((t,v)=>t+dot(v,v),0)/cal.length;kernels[m]=(x,y)=>dot(p(x),p(y))/Math.max(scale,1e-10)+.01;}
for(let family of ["familiar","unfamiliar"])for(let h=0;h<held.length;h++){let {a,x,q}=held[h],f=family==="familiar"?phi:alt,target=v=>dot(a,f(v)),yq=q.map(target);
for(let budget of [8,16,32]){let xs=x.slice(0,budget),ys=xs.map(target),base=predict(xs,ys,q,kernel,.03),baseL=fitLOO(xs,ys,kernel,.03),score=p=>p.reduce((v,r,i)=>v+(r-yq[i])**2,0)/Math.max(1e-12,dot(yq,yq));
rows.push({s,count,family,h,budget,method:"kernel",error:score(base),weight:0});
for(let [m,k] of Object.entries(kernels)){let p=predict(xs,ys,q,k,.03),pl=fitLOO(xs,ys,k,.03);let delta=sub(pl,baseL),res=sub(ys,baseL),weight=Math.max(0,Math.min(1,dot(delta,res)/(dot(delta,delta)+.1)));let blend=p.map((v,i)=>weight*v+(1-weight)*base[i]);rows.push({s,count,family,h,budget,method:m,error:score(p),weight:1},{s,count,family,h,budget,method:m+"_adaptive",error:score(blend),weight});
}
}
}
}
}
return{protocol:{seeds:5,total_source_inputs:2048,source_counts:[4,16,64],source_features:24,latent_rank:4,held_per_seed:8,query:128,gate:"support leave-one-out convex blending, no query labels"},rows}}
console.log(JSON.stringify(run()));
