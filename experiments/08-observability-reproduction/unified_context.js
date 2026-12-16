function run(){
let seed=1;const rnd=()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return(seed+.5)/4294967296},normal=()=>Math.sqrt(-2*Math.log(rnd()))*Math.cos(2*Math.PI*rnd());
const mat=(n,m,f)=>Array.from({length:n},(_,i)=>Array.from({length:m},(_,j)=>f(i,j))),dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0),tr=a=>a[0].map((_,j)=>a.map(r=>r[j])),mv=(a,x)=>a.map(r=>dot(r,x)),mm=(a,b)=>{let t=tr(b);return a.map(r=>t.map(c=>dot(r,c)))},sub=(a,b)=>a.map((x,i)=>x-b[i]),add=(a,b)=>a.map((x,i)=>x+b[i]),sc=(a,s)=>a.map(x=>x*s),eye=n=>mat(n,n,(i,j)=>+(i===j));
function inv(a){let n=a.length,b=a.map((r,i)=>r.concat(eye(n)[i]));for(let i=0;i<n;i++){let p=i;for(let j=i+1;j<n;j++)if(Math.abs(b[j][i])>Math.abs(b[p][i]))p=j;[b[i],b[p]]=[b[p],b[i]];let z=b[i][i];if(Math.abs(z)<1e-13)throw Error("singular");for(let j=0;j<2*n;j++)b[i][j]/=z;for(let j=0;j<n;j++)if(j!==i){let c=b[j][i];for(let k=0;k<2*n;k++)b[j][k]-=c*b[i][k]}}return b.map(r=>r.slice(n))}
function ridge(X,Y,l=.03){let T=tr(X),A=mm(T,X);A.forEach((r,i)=>r[i]+=l);return tr(mm(inv(A),mm(T,Y)))}
const en=a=>a.reduce((s,r)=>s+dot(r,r),0),err=(p,y)=>en(p.map((v,i)=>sub(v,y[i])))/Math.max(en(y),1e-12),sample=n=>mat(n,2,()=>2*rnd()-1);
const families=[x=>[Math.tanh(2*x[0]),Math.tanh(2*x[1]),Math.tanh(2*(x[0]-x[1]))],x=>[Math.sin(3*x[0]),Math.sin(3*x[1]),Math.cos(3*(x[0]+x[1]))],x=>[x[0]*x[1],x[0]*Math.tanh(3*x[1]),x[1]*x[1]-.3]];
function adam(p){let m=p.map(()=>0),v=p.map(()=>0),t=0;return(g,lr)=>{t++;for(let i=0;i<p.length;i++){m[i]=.9*m[i]+.1*g[i];v[i]=.999*v[i]+.001*g[i]*g[i];p[i]-=lr*(m[i]/(1-.9**t))/(Math.sqrt(v[i]/(1-.999**t))+1e-8)}}}
function trainTeacher(fam){
let A=mat(2,3,()=>normal()*.5),truth=x=>mv(A,families[fam](x)),D=6,p=Array.from({length:D*5+2},()=>normal()*.3),update=adam(p),x=sample(192),y=x.map(truth);
function forward(x){let h=Array.from({length:D},(_,j)=>Math.tanh(p[j*5]*x[0]+p[j*5+1]*x[1]+p[j*5+2])),v=[p[D*5],p[D*5+1]];for(let j=0;j<D;j++)for(let c=0;c<2;c++)v[c]+=h[j]*p[j*5+3+c];return{h,v}}
for(let t=0;t<500;t++){let g=p.map(()=>0);for(let b=0;b<4;b++){let i=Math.floor(rnd()*x.length),{h,v}=forward(x[i]),e=sc(sub(v,y[i]),.25);for(let c=0;c<2;c++)g[D*5+c]+=e[c];for(let j=0;j<D;j++){let o=j*5,u=(1-h[j]*h[j])*(e[0]*p[o+3]+e[1]*p[o+4]);g[o]+=u*x[i][0];g[o+1]+=u*x[i][1];g[o+2]+=u;for(let c=0;c<2;c++)g[o+3+c]+=e[c]*h[j]}}update(g,.018)}
let q=sample(64),fn=x=>forward(x).v,jac=x=>{let h=forward(x).h;return mat(2,2,(c,k)=>h.reduce((s,z,j)=>s+(1-z*z)*p[j*5+3+c]*p[j*5+k],0))};return {fam,fn,jac,quality:err(q.map(fn),q.map(truth))}
}
let records=[],qualification=[];
for(let s=0;s<3;s++){seed=9713+s;
let W=mat(10,2,()=>normal()*1.7),bias=Array.from({length:10},()=>normal()*.5),feature=x=>[1,x[0],x[1],...mv(W,x).map((v,j)=>Math.tanh(v+bias[j]))],d=13;
let source=Array.from({length:16},(_,i)=>trainTeacher(i%2)),held=Array.from({length:12},(_,i)=>trainTeacher(i%3));for(let [set,ts] of [["source",source],["held",held]])ts.forEach((t,i)=>qualification.push({s,set,i,fam:t.fam,error:t.quality}));
let bank=source.map(t=>{let x=sample(96);return{x,y:x.map(t.fn),j:x.map(t.jac),f:x.map(feature)}}),weights=bank.map(b=>ridge(b.f,b.y,.03)),means=[0,1].map(c=>Array.from({length:d},(_,i)=>weights.reduce((v,w)=>v+w[c][i],0)/weights.length)),C=[0,1].map(c=>mat(d,d,(i,j)=>weights.reduce((v,w)=>v+(w[c][i]-means[c][i])*(w[c][j]-means[c][j]),0)/weights.length+(i===j?.01:0)));
function pipeline(xs,ys,prior=true){let F=xs.map(feature),models=[];for(let c=0;c<2;c++){let y=ys.map(v=>v[c]),mu=prior?means[c]:Array(d).fill(0),cov=prior?C[c]:eye(d),K=mm(mm(F,cov),tr(F)),r=sub(y,mv(F,mu)),best=null;for(let l of [.003,.03,.3]){let A=K.map((v,i)=>v.map((z,j)=>z+(i===j?l:0))),ai=inv(A),a=mv(ai,r),e=a.reduce((v,z,i)=>v+(z/ai[i][i])**2,0);if(!best||e<best.e)best={e,a}}models.push(add(mu,mv(mm(cov,tr(F)),best.a)))}return x=>mv(models,feature(x))}
function context(x,y,j,priv){let n=x.length,v=Array(2*d+4+4).fill(0);for(let i=0;i<n;i++){let f=feature(x[i]);for(let c=0;c<2;c++)for(let k=0;k<d;k++)v[c*d+k]+=f[k]*y[i][c]/n;for(let k=0;k<4;k++)if(priv)v[2*d+k]+=j[i][Math.floor(k/2)][k%2]/n;v[2*d+4]+=y[i][0]**2/n;v[2*d+5]+=y[i][1]**2/n}v[2*d+6]=Math.log2(n)/4;v[2*d+7]=priv?1:0;return v}
let L=2*d+8,H=14,K=2*d,off=H*(L+1);
let init=Array.from({length:off+K*(H+1)},()=>normal()*.045);
function learner(mode){let p=init.slice(),update=adam(p);
function encode(v){return Array.from({length:H},(_,j)=>{let o=j*(L+1);return Math.tanh(dot(p.slice(o,o+L),v)+p[o+L])})}
function decode(z){return mat(2,d,(c,k)=>{let o=off+(c*d+k)*(H+1);return dot(p.slice(o,o+H),z)+p[o+H]})}
function step(v,f,y){let z=encode(v),D=decode(z),g=p.map(()=>0),gz=Array(H).fill(0);for(let i=0;i<f.length;i++){let e=sc(sub(mv(D,f[i]),y[i]),1/f.length);for(let c=0;c<2;c++)for(let k=0;k<d;k++){let w=e[c]*f[i][k],o=off+(c*d+k)*(H+1);g[o+H]+=w;for(let j=0;j<H;j++){g[o+j]+=w*z[j];gz[j]+=w*p[o+j]}}}for(let j=0;j<H;j++){let o=j*(L+1),w=gz[j]*(1-z[j]**2);g[o+L]=w;for(let k=0;k<L;k++)g[o+k]=w*v[k]}update(g,.005)}
return {step,predict:v=>{let M=decode(encode(v));return x=>mv(M,feature(x))},params:p.length}}
let models={behavior:learner(),privileged:learner(),distilled:learner()},episodes=1800;
for(let t=0;t<episodes;t++){let b=bank[Math.floor(rnd()*bank.length)],n=[4,8,16][Math.floor(rnd()*3)],ids=Array.from({length:96},(_,i)=>i);for(let k=0;k<n+8;k++){let j=k+Math.floor(rnd()*(96-k));[ids[k],ids[j]]=[ids[j],ids[k]]}
let ix=ids.slice(0,n),iq=ids.slice(n,n+8),xs=ix.map(i=>b.x[i]),ys=ix.map(i=>b.y[i]),js=ix.map(i=>b.j[i]),fq=iq.map(i=>b.f[i]),yq=iq.map(i=>b.y[i]),vb=context(xs,ys,js,false),vp=context(xs,ys,js,true);
models.behavior.step(vb,fq,yq);models.privileged.step(vp,fq,yq);
let ydist=t<600?iq.map(i=>null):yq;if(t<600){let fn=pipeline(xs,ys);ydist=iq.map(i=>fn(b.x[i]))}
models.distilled.step(vb,fq,ydist)
}
for(let i=0;i<held.length;i++){let t=held[i],x=sample(16),y=x.map(t.fn),j=x.map(t.jac),q=sample(64),yq=q.map(t.fn),starts=sample(16).map(v=>sc(v,.6));
for(let n of [4,8,16]){let xs=x.slice(0,n),ys=y.slice(0,n),js=j.slice(0,n),vb=context(xs,ys,js,false),vp=context(xs,ys,js,true),fns={ridge:pipeline(xs,ys,false),math_prior:pipeline(xs,ys,true),behavior:models.behavior.predict(vb),privileged:models.privileged.predict(vp),distilled:models.distilled.predict(vb)};
let step=(x,f)=>add(sc(x,.65),sc(f(x),.25));for(let [method,f] of Object.entries(fns)){let a=starts.map(v=>v.slice()),b=starts.map(v=>v.slice()),curve=[];for(let k=0;k<6;k++){a=a.map(v=>step(v,f));b=b.map(v=>step(v,t.fn));curve.push(err(a,b))}records.push({s,i,fam:t.fam,regime:t.fam===2?"unseen_family":"held_teacher",n,method,one_step_residual:err(q.map(f),yq),rollout6:curve[5],curve})}
}
}
}
return {protocol:{seeds:3,source_teachers_per_seed:16,held_teachers_per_seed:12,source_bank_inputs:96,teacher_updates:500,meta_updates:1800,distill_updates:600,context_dim:14,query_dim:13,scope:"small independently trained 2D MLP transition teachers; learned set summary hypernetwork, not general architecture encoder"},qualification,records}}
console.log(JSON.stringify(run()));
