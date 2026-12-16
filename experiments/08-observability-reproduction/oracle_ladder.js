function run(){
let seed=1;const rnd=()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return(seed+.5)/4294967296},normal=()=>Math.sqrt(-2*Math.log(rnd()))*Math.cos(2*Math.PI*rnd());
const mat=(n,m,f)=>Array.from({length:n},(_,i)=>Array.from({length:m},(_,j)=>f(i,j))),dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0),tr=a=>a[0].map((_,j)=>a.map(r=>r[j])),mv=(a,x)=>a.map(r=>dot(r,x)),mm=(a,b)=>{let t=tr(b);return a.map(r=>t.map(c=>dot(r,c)))},sub=(a,b)=>a.map((x,i)=>x-b[i]),sc=(a,s)=>a.map(x=>x*s),eye=n=>mat(n,n,(i,j)=>+(i===j)),unit=a=>sc(a,1/Math.max(Math.sqrt(dot(a,a)),1e-15));
function inv(a){let n=a.length,b=a.map((r,i)=>r.concat(eye(n)[i]));for(let i=0;i<n;i++){let p=i;for(let j=i+1;j<n;j++)if(Math.abs(b[j][i])>Math.abs(b[p][i]))p=j;[b[i],b[p]]=[b[p],b[i]];let z=b[i][i];if(Math.abs(z)<1e-13)throw Error("singular");for(let j=0;j<2*n;j++)b[i][j]/=z;for(let j=0;j<n;j++)if(j!==i){let c=b[j][i];for(let k=0;k<2*n;k++)b[j][k]-=c*b[i][k]}}return b.map(r=>r.slice(n))}
function ridge(x,y,l=.03){let t=tr(x),a=mm(t,x);a.forEach((r,i)=>r[i]+=l);return mv(inv(a),mv(t,y))}
function krr(x,y,q,k,l=.03){let a=mat(x.length,x.length,(i,j)=>k(x[i],x[j])+(i===j?l:0)),alpha=mv(inv(a),y);return q.map(v=>dot(x.map(u=>k(v,u)),alpha))}
function eig(C,k){let B=[];for(let j=0;j<k;j++){let v=unit(Array.from({length:C.length},()=>normal()));for(let t=0;t<100;t++){v=mv(C,v);for(let u of B)v=sub(v,sc(u,dot(u,v)));v=unit(v)}B.push(v)}return B}
function cov(rows){let d=rows[0].length;return mat(d,d,(i,j)=>rows.reduce((s,r)=>s+r[i]*r[j],0)/rows.length)}
const error=(p,y)=>dot(sub(p,y),sub(p,y))/Math.max(dot(y,y),1e-12);
function orth(n,k){let q=[];while(q.length<k){let v=Array.from({length:n},()=>normal());for(let u of q)v=sub(v,sc(u,dot(u,v)));if(dot(v,v)>1e-8)q.push(unit(v))}return q}
let rows=[],coverage=[];
for(let s=0;s<5;s++){seed=7840+s;let d=8,U=orth(d,3),V=orth(d,3),sample=n=>mat(n,d,()=>normal()*.6),source=sample(128),calib=sample(128);
const fns=[z=>Math.tanh(2*z),z=>Math.sin(2*z),z=>z*z-.36],dfs=[z=>2*(1-Math.tanh(2*z)**2),z=>2*Math.cos(2*z),z=>2*z],ddfs=[z=>-8*Math.tanh(2*z)*(1-Math.tanh(2*z)**2),z=>-4*Math.sin(2*z),z=>2];
for(let family=0;family<3;family++){let f=fns[family],df=dfs[family],ddf=ddfs[family],phi=(x,B=U)=>mv(B,x).map(f),coefs=mat(6,3,()=>normal()),teachers=coefs.map(a=>x=>dot(a,phi(x))),grads=coefs.flatMap(a=>source.map(x=>{let z=mv(U,x);return Array.from({length:d},(_,i)=>a.reduce((sum,v,j)=>sum+v*df(z[j])*U[j][i],0))})),hess=coefs.flatMap(a=>source.flatMap(x=>{let z=mv(U,x);return mat(d,d,(i,j)=>a.reduce((sum,v,k)=>sum+v*ddf(z[k])*U[k][i]*U[k][j],0))}));
let G=cov(grads),H=cov(hess),Ag=eig(G,3),Ah=eig(H,3),R=orth(d,3);let proj=B=>U.reduce((s,u)=>s+B.reduce((v,b)=>v+dot(u,b)**2,0),0)/3;
coverage.push({s,family,method:"AGOP",coverage:proj(Ag)},{s,family,method:"Hessian",coverage:proj(Ah)},{s,family,method:"random",coverage:proj(R)});
let feat={oracle:x=>[1,...phi(x)],bank:x=>[1,...teachers.map(g=>g(x))],compressed:x=>[1,...mv(teachers.map(g=>calib.map(g)),calib.map(v=>Math.exp(-dot(sub(v,x),sub(v,x))/2))).map(v=>v/calib.length)]}; // compressed control defined below as actual rank-1 SVD projection of teacher outputs
let tc=calib.map(x=>teachers.map(g=>g(x))),B1=eig(cov(tc),1);
feat.compressed=x=>[1,...mv(B1,teachers.map(g=>g(x)))];
let standard=(x,y)=>Math.exp(-dot(sub(x,y),sub(x,y))/2.5),metric=B=>(x,y)=>Math.exp(-(dot(mv(B,sub(x,y)),mv(B,sub(x,y)))+.05*dot(sub(x,y),sub(x,y)))/1.2);
for(let regime of ["in","out"])for(let h=0;h<6;h++){let a=Array.from({length:3},()=>normal()),target=x=>dot(a,phi(x,regime==="in"?U:V)),x=sample(128),q=sample(128),y=x.map(target),yq=q.map(target);
for(let n of [8,16,32,128]){
let xs=x.slice(0,n),ys=y.slice(0,n);
for(let [name,F] of Object.entries(feat)){let w=ridge(xs.map(F),ys);rows.push({s,family,regime,h,n,method:name,error:error(q.map(v=>dot(w,F(v))),yq)})}
if(n!==128){for(let [name,k] of [["kernel",standard],["AGOP",metric(Ag)],["Hessian",metric(Ah)],["random_metric",metric(R)]])rows.push({s,family,regime,h,n,method:name,error:error(krr(xs,ys,q,k),yq)});}
}
}
}
}
return{protocol:{seeds:5,dimension:8,latent_rank:3,source_teachers:6,source_inputs:128,held_targets:6,query:128,scope:"constructed analytic teacher functions, exact derivatives, not trained networks"},rows,coverage}}
console.log(JSON.stringify(run()));
