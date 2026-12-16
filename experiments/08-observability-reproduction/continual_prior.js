function run(){
let seed=1;const rnd=()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return(seed+.5)/4294967296},normal=()=>Math.sqrt(-2*Math.log(rnd()))*Math.cos(2*Math.PI*rnd());
const mat=(n,m,f)=>Array.from({length:n},(_,i)=>Array.from({length:m},(_,j)=>f(i,j))),dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0),tr=a=>a[0].map((_,j)=>a.map(r=>r[j])),mv=(a,x)=>a.map(r=>dot(r,x)),mm=(a,b)=>{let t=tr(b);return a.map(r=>t.map(c=>dot(r,c)))},sub=(a,b)=>a.map((x,i)=>x-b[i]),sc=(a,s)=>a.map(x=>x*s),eye=n=>mat(n,n,(i,j)=>+(i===j));
function inv(a){let n=a.length,b=a.map((r,i)=>r.concat(eye(n)[i]));for(let i=0;i<n;i++){let p=i;for(let j=i+1;j<n;j++)if(Math.abs(b[j][i])>Math.abs(b[p][i]))p=j;[b[i],b[p]]=[b[p],b[i]];let z=b[i][i];if(Math.abs(z)<1e-13)throw Error("singular");for(let j=0;j<2*n;j++)b[i][j]/=z;for(let j=0;j<n;j++)if(j!==i){let c=b[j][i];for(let k=0;k<2*n;k++)b[j][k]-=c*b[i][k]}}return b.map(r=>r.slice(n))}
function fit(X,y,l=.04){let T=tr(X),A=mm(T,X);A.forEach((r,i)=>r[i]+=l);return mv(inv(A),mv(T,y))}
const unit=v=>{let z=Math.sqrt(dot(v,v));return z<1e-9?null:sc(v,1/z)};
function append(B,v){for(let u of B)v=sub(v,sc(u,dot(v,u)));let u=unit(v);return u?[...B,u]:B.slice()}
const err=(p,y)=>dot(sub(p,y),sub(p,y))/Math.max(dot(y,y),1e-10);
const input=n=>mat(n,2,()=>2*rnd()-1);
const f=[x=>[Math.sin(2*x[0]),Math.sin(2*x[1]),x[0]*x[1]],x=>[Math.cos(3*x[0]),Math.cos(3*x[1]),Math.sin(3*(x[0]-x[1]))],x=>[Math.sin(5*x[0]),Math.cos(5*x[1]),Math.sin(4*x[0]+3*x[1])]];
function pca(ws,k){let d=ws[0].length,C=mat(d,d,(i,j)=>ws.reduce((s,w)=>s+w[i]*w[j],0)/ws.length),B=[];for(let i=0;i<k;i++){let v=unit(Array.from({length:d},()=>normal()));for(let t=0;t<45;t++){v=mv(C,v);for(let b of B)v=sub(v,sc(b,dot(v,b)));v=unit(v);if(!v)break}if(!v)break;B.push(v)}return B}
const rows=[],ret=[];
for(let s=0;s<5;s++){seed=6170+s;let d=32,W=mat(d,2,()=>2.5*normal()),b=Array.from({length:d},()=>normal()),feature=x=>mv(W,x).map((v,i)=>Math.tanh(v+b[i]));
let make=(fam)=>{let a=Array.from({length:3},()=>normal()),x=input(64),q=input(128),fn=v=>dot(a,f[fam](v));return {fam,x:x.map(feature),y:x.map(fn),q:q.map(feature),yq:q.map(fn)}};
let base=Array.from({length:6},()=>make(0)),tasks=Array.from({length:15},(_,i)=>make(i%3===0?1:i%3===1?1:2)); // novel family repeated, then another novel family
let baseW=base.map(t=>fit(t.x,t.y)),prior=pca(baseW,3),learned=prior.slice(),random=prior.slice(),joint=prior.slice(),history=baseW.slice(),past=[];
function pred(t,B,n){let X=t.x.slice(0,n).map(v=>[1,...mv(B,v)]),w=fit(X,t.y.slice(0,n));return t.q.map(v=>dot(w,[1,...mv(B,v)]))}
function generic(t,n){let X=t.x.slice(0,n).map(v=>[1,...v]),w=fit(X,t.y.slice(0,n));return t.q.map(v=>dot(w,[1,...v]))}
for(let i=0;i<tasks.length;i++){let t=tasks[i];let banks={frozen:prior,consolidated:learned,random_expansion:random,joint_replay:joint};
for(let n of [4,8,16,32]){let g=generic(t,n);rows.push({s,i,fam:t.fam,n,method:"generic",rank:d,error:err(g,t.yq)});for(let [method,B] of Object.entries(banks)){let p=pred(t,B,n);rows.push({s,i,fam:t.fam,n,method,rank:B.length,error:err(p,t.yq)});}
 // independent residual has no transfer, fits generic correction to frozen prior via ridge in original feature space.
 let X=t.x.slice(0,n),Y=t.y.slice(0,n),P=X.map(v=>[1,...mv(prior,v)]),w=fit(P,Y),r=Y.map((y,j)=>y-dot(w,P[j])),u=fit(X,r,.1);
 rows.push({s,i,fam:t.fam,n,method:"independent_residual",rank:d+prior.length,error:err(t.q.map(v=>dot(w,[1,...mv(prior,v)])+dot(u,v)),t.yq)});
}
let w=fit(t.x,t.y);history.push(w);learned=append(learned,w);random=append(random,Array.from({length:d},()=>normal()));joint=pca(history,Math.min(learned.length,history.length));past.push(t);
for(let [method,B] of Object.entries({frozen:prior,consolidated:learned,random_expansion:random,joint_replay:joint})){let errors=[...base,...past].map(v=>err(pred(v,B,64),v.yq));ret.push({s,i,method,rank:B.length,error:errors.reduce((a,b)=>a+b,0)/errors.length,base_error:errors.slice(0,6).reduce((a,b)=>a+b,0)/6})}
ret.push({s,i,method:"independent_storage",rank:d*past.length+prior.length,error:[...base,...past].map(v=>err(generic(v,64),v.yq)).reduce((a,b)=>a+b,0)/(6+past.length),base_error:base.map(v=>err(generic(v,64),v.yq)).reduce((a,b)=>a+b,0)/6});
}
}
return {protocol:{seeds:5,base_tasks:6,sequential_tasks:15,full_support:64,query:128,feature_dim:32,initial_rank:3,scope:"synthetic scalar functions; acquisition scored before expansion"},rows,ret}}
console.log(JSON.stringify(run()));
