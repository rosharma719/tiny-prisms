function run(){
let seed=1;const rnd=()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return(seed+.5)/4294967296},normal=()=>Math.sqrt(-2*Math.log(rnd()))*Math.cos(2*Math.PI*rnd());
const mat=(n,m,f)=>Array.from({length:n},(_,i)=>Array.from({length:m},(_,j)=>f(i,j))),dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0),tr=a=>a[0].map((_,j)=>a.map(r=>r[j])),mv=(a,x)=>a.map(r=>dot(r,x)),mm=(a,b)=>{let t=tr(b);return a.map(r=>t.map(c=>dot(r,c)))},sub=(a,b)=>a.map((x,i)=>x-b[i]),sc=(a,s)=>a.map(x=>x*s),unit=a=>sc(a,1/Math.max(Math.sqrt(dot(a,a)),1e-15));
function inv(a){let n=a.length,b=a.map((r,i)=>r.concat(Array.from({length:n},(_,j)=>+(i===j))));for(let i=0;i<n;i++){let p=i;for(let j=i+1;j<n;j++)if(Math.abs(b[j][i])>Math.abs(b[p][i]))p=j;[b[i],b[p]]=[b[p],b[i]];let z=b[i][i];if(Math.abs(z)<1e-13)throw Error("singular");for(let j=0;j<2*n;j++)b[i][j]/=z;for(let j=0;j<n;j++)if(j!==i){let c=b[j][i];for(let k=0;k<2*n;k++)b[j][k]-=c*b[i][k]}}return b.map(r=>r.slice(n))}
const err=(p,y)=>dot(sub(p,y),sub(p,y))/Math.max(dot(y,y),1e-12);
function fit(X,y,l=.01){let t=tr(X),a=mm(t,X);a.forEach((r,i)=>r[i]+=l);return mv(inv(a),mv(t,y))}
function solve(x,y,q,k,l){let a=mat(x.length,x.length,(i,j)=>k(x[i],x[j])+(i===j?l:0)),ai=inv(a),alpha=mv(ai,y);return{loo:y.map((v,i)=>v-alpha[i]/ai[i][i]),pred:q.map(v=>dot(x.map(u=>k(v,u)),alpha))}}
function best(x,y,q,ks){let b=null;for(let [name,k] of ks)for(let l of [.01,.1]){let r=solve(x,y,q,k,l),e=err(r.loo,y);if(!b||e<b.e)b={...r,e,name,l}}return b}
function train(x,y,d,h,steps,sched){let p=Array.from({length:h*(d+2)+1},(_,i)=>i===h*(d+2)?0:normal()*.45),initial=p.slice(),m=p.map(()=>0),v=p.map(()=>0);
function hidden(p,x){return Array.from({length:h},(_,i)=>{let j=i*(d+2),a=p[j+d];for(let k=0;k<d;k++)a+=p[j+k]*x[k];return Math.tanh(a)})}
function forward(p,x){let z=hidden(p,x);return z.reduce((s,a,i)=>s+a*p[i*(d+2)+d+1],p.at(-1))}
for(let t=1;t<=steps;t++){let g=p.map(()=>0);for(let j=0;j<4;j++){let i=sched[(t-1)*4+j],a=x[i],z=hidden(p,a),e=(z.reduce((s,v,k)=>s+v*p[k*(d+2)+d+1],p.at(-1))-y[i])/4;g[g.length-1]+=e;for(let k=0;k<h;k++){let o=k*(d+2),u=e*p[o+d+1]*(1-z[k]*z[k]);for(let l=0;l<d;l++)g[o+l]+=u*a[l];g[o+d]+=u;g[o+d+1]+=e*z[k]}}
for(let i=0;i<p.length;i++){m[i]=.9*m[i]+.1*g[i];v[i]=.999*v[i]+.001*g[i]*g[i];p[i]-=.018*m[i]/(1-.9**t)/(Math.sqrt(v[i]/(1-.999**t))+1e-8)}}
return{hidden:x=>hidden(p,x),random:x=>hidden(initial,x),output:x=>forward(p,x),weights:Array.from({length:h},(_,i)=>p[i*(d+2)+d+1]),gradient:x=>{let z=hidden(p,x);return Array.from({length:d},(_,j)=>z.reduce((s,u,i)=>s+p[i*(d+2)+d+1]*(1-u*u)*p[i*(d+2)+j],0))}}}
const fs=[x=>[Math.tanh(2*x[0]),Math.tanh(2*x[1]),Math.tanh(x[0]+x[2])],x=>[Math.sin(3*x[0]),Math.cos(3*x[1]),Math.sin(2*x[1]+2*x[2])],x=>[x[0]*x[1],x[2]*Math.tanh(2*x[0]),x[1]*x[2]],x=>[Math.cos(4*x[3]),Math.sin(3*x[4]),x[3]*x[5]]];
let rows=[],quality=[],coverage=[];
for(let s=0;s<3;s++){seed=9471+s;let d=6,h=10,sample=n=>mat(n,d,()=>2*rnd()-1),source=sample(192),calib=sample(128),q0=sample(128);
let teachers=[];for(let fam=0;fam<3;fam++)for(let j=0;j<4;j++){let a=Array.from({length:3},()=>normal()),f=x=>dot(a,fs[fam](x)),y=source.map(f),schedule=Array.from({length:3600},()=>Math.floor(rnd()*source.length)),t=train(source,y,d,h,900,schedule);teachers.push(t);quality.push({s,fam,j,error:err(q0.map(t.output),q0.map(f))})}
let F={oracle:x=>fs.slice(0,3).flatMap(f=>f(x)),hidden:x=>teachers.flatMap(t=>t.hidden(x)),random:x=>teachers.flatMap(t=>t.random(x)),output:x=>teachers.map(t=>t.output(x)),weighted:x=>teachers.flatMap(t=>t.hidden(x).map((v,i)=>v*t.weights[i]))};
// Calibration-only standardization, for hidden banks and kernel comparisons.
let stats={};for(let [name,fn] of Object.entries(F)){let r=calib.map(fn),m=r[0].map((_,j)=>r.reduce((a,v)=>a+v[j],0)/r.length),sd=m.map((v,j)=>Math.sqrt(r.reduce((a,x)=>a+(x[j]-v)**2,0)/r.length)+.0001);stats[name]={m,sd};if(name!=="weighted")F[name]=x=>fn(x).map((v,j)=>(v-m[j])/sd[j]);else F[name]=x=>fn(x).map((v,j)=>v-m[j])}
// Select actual functions using pivoted Gram-Schmidt on source-only calibration.
let H=tr(calib.map(F.hidden)),rem=H.map(v=>v.slice()),selected=[];for(let k=0;k<24;k++){let scores=rem.map((v,j)=>selected.includes(j)?-1:dot(v,v)),i=scores.indexOf(Math.max(...scores));selected.push(i);let u=unit(rem[i]);rem=rem.map(v=>sub(v,sc(u,dot(v,u))))}
F.selected12=x=>selected.slice(0,12).map(i=>F.hidden(x)[i]);F.selected24=x=>selected.map(i=>F.hidden(x)[i]);let randomIds=Array.from({length:H.length},(_,i)=>i);for(let i=randomIds.length-1;i>0;i--){let j=Math.floor(rnd()*(i+1));[randomIds[i],randomIds[j]]=[randomIds[j],randomIds[i]]}F.random24=x=>randomIds.slice(0,24).map(i=>F.hidden(x)[i]);
let grads=teachers.flatMap(t=>calib.slice(0,32).map(t.gradient)),G=mat(d,d,(i,j)=>grads.reduce((a,v)=>a+v[i]*v[j],0)/grads.length),trace=G.reduce((a,v,i)=>a+v[i],0);coverage.push({s,agop_relevant_mass:(G[0][0]+G[1][1]+G[2][2])/trace});
for(let fam=0;fam<4;fam++)for(let j=0;j<4;j++){let a=Array.from({length:3},()=>normal()),f=x=>dot(a,fs[fam](x)),x=sample(96),q=sample(96),y=x.map(f),yq=q.map(f);
for(let n of [8,16,32,96]){let xs=x.slice(0,n),ys=y.slice(0,n);
if(n===96){for(let [name,fn] of Object.entries(F)){let w=fit(xs.map(v=>[1,...fn(v)]),ys,.03);rows.push({s,fam,j,n,method:name,error:err(q.map(v=>dot(w,[1,...fn(v)])),yq)})}continue}
let raw=(a,b)=>dot(sub(a,b),sub(a,b)),struct=(a,b)=>raw(a.slice(0,3),b.slice(0,3)),agop=(a,b)=>{let z=sub(a,b);return dot(z,mv(G,z))*3/Math.max(trace,1e-8)+.05*dot(z,z)},kernels=(metric)=>[.4,1.5,5].map(b=>[String(b),(x,y)=>Math.exp(-metric(x,y)/b)]),baseline=best(xs,ys,q,kernels(raw)),st=best(xs,ys,q,kernels(struct)),ag=best(xs,ys,q,kernels(agop));for(let [method,p] of [["generic",baseline],["structural",st],["AGOP",ag]])rows.push({s,fam,j,n,method,error:err(p.pred,yq)});
for(let [name,fn] of Object.entries(F)){let all=xs.concat(q).map(fn),scale=all.slice(0,n).reduce((a,v)=>a+dot(v,v),0)/n,k=(a,b)=>{let i=xs.indexOf(a);let u=i>=0?all[i]:all[n+q.indexOf(a)];let j=xs.indexOf(b);let v=j>=0?all[j]:all[n+q.indexOf(b)];return 1+dot(u,v)/Math.max(scale,1e-8)},p=best(xs,ys,q,[[name,k]]),delta=sub(p.loo,baseline.loo),res=sub(ys,baseline.loo),g=Math.max(0,Math.min(1,dot(delta,res)/(dot(delta,delta)+.03)));rows.push({s,fam,j,n,method:name,error:err(p.pred,yq)},{s,fam,j,n,method:name+"_adaptive",error:err(p.pred.map((v,i)=>g*v+(1-g)*baseline.pred[i]),yq),gate:g})}
}
}
}
return{protocol:{seeds:3,source_teachers:12,source_inputs:192,hidden_width:10,adam_steps:900,source_families:3,target_tasks_per_family:4,scope:"independently trained small MLP scalar teachers; fixed known relevant input split only for structural kernel"},rows,quality,coverage}}
console.log(JSON.stringify(run()));
