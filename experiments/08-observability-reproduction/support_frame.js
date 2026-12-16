function run(){
let seed=1;const rnd=()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return(seed+.5)/4294967296},normal=()=>Math.sqrt(-2*Math.log(rnd()))*Math.cos(2*Math.PI*rnd());
const mat=(n,m,f)=>Array.from({length:n},(_,i)=>Array.from({length:m},(_,j)=>f(i,j))),dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0),tr=a=>a[0].map((_,j)=>a.map(r=>r[j])),mv=(a,x)=>a.map(r=>dot(r,x)),mm=(a,b)=>{let t=tr(b);return a.map(r=>t.map(c=>dot(r,c)))},sub=(a,b)=>a.map((x,i)=>x-b[i]),sc=(a,s)=>a.map(x=>x*s),en=a=>a.reduce((s,r)=>s+dot(r,r),0),err=(p,y)=>en(p.map((v,i)=>sub(v,y[i])))/Math.max(en(y),1e-12);
function inv(a){let n=a.length,b=a.map((r,i)=>r.concat(Array.from({length:n},(_,j)=>+(i===j))));let ld=0;for(let i=0;i<n;i++){let z=b[i][i];if(!(z>1e-12))throw Error("non SPD");ld+=Math.log(z);for(let j=i;j<2*n;j++)b[i][j]/=z;for(let j=0;j<n;j++)if(j!==i){let c=b[j][i];for(let k=i;k<2*n;k++)b[j][k]-=c*b[i][k]}}return{ai:b.map(r=>r.slice(n)),ld}}
function adam(p){let m=p.map(()=>0),v=p.map(()=>0),t=0;return(g,lr)=>{t++;for(let i=0;i<p.length;i++){m[i]=.9*m[i]+.1*g[i];v[i]=.999*v[i]+.001*g[i]*g[i];p[i]-=lr*(m[i]/(1-.9**t))/(Math.sqrt(v[i]/(1-.999**t))+1e-8)}}}
const d=4,h=10,stride=9,sample=n=>mat(n,d,()=>2*rnd()-1);
const families=[x=>[Math.tanh(2*x[0]),Math.tanh(2*x[1]),Math.tanh(2*(x[0]-x[2]))],x=>[Math.sin(3*x[0]),Math.cos(3*x[1]),Math.sin(2*(x[1]+x[3]))],x=>[x[0]*x[1],x[2]*Math.tanh(3*x[0]),x[1]*x[3]]];
function train(fam,arch){let A=mat(d,3,()=>normal()*.5),truth=x=>mv(A,families[fam](x)),X=sample(192),Y=X.map(truth),p=Array.from({length:h*stride+d},()=>normal()*.4),up=adam(p),act=arch==="tanh"?Math.tanh:x=>Math.max(0,x),der=arch==="tanh"?z=>1-z*z:z=>+(z>0);
function hidden(x){return Array.from({length:h},(_,j)=>act(dot(p.slice(j*stride,j*stride+d),x)+p[j*stride+d]))}
function fn(x){let z=hidden(x),v=p.slice(h*stride);for(let j=0;j<h;j++)for(let c=0;c<d;c++)v[c]+=z[j]*p[j*stride+d+1+c];return v}
for(let t=0;t<600;t++){let g=p.map(()=>0);for(let b=0;b<4;b++){let i=Math.floor(rnd()*X.length),x=X[i],z=hidden(x),e=sc(sub(fn(x),Y[i]),.25);for(let c=0;c<d;c++)g[h*stride+c]+=e[c];for(let j=0;j<h;j++){let o=j*stride,u=der(z[j])*dot(e,p.slice(o+d+1,o+stride));for(let k=0;k<d;k++){g[o+k]+=u*x[k];g[o+d+1+k]+=e[k]*z[j]}g[o+d]+=u}}up(g,.016)}
let q=sample(96);return{fn,quality:err(q.map(fn),q.map(truth)),fam,arch}}
function frame(vs,tol=1e-8){let B=[],scale=Math.max(...vs.map(v=>dot(v,v)),1e-12);for(let j=0;j<d;j++){let rs=vs.map(x=>B.reduce((v,u)=>sub(v,sc(u,dot(u,v))),x.slice())),k=rs.reduce((a,v,i)=>dot(v,v)>dot(rs[a],rs[a])?i:a,0),z=dot(rs[k],rs[k]);if(z<tol*scale)break;B.push(sc(rs[k],1/Math.sqrt(z)))}return B}
function orth(){return frame(mat(d,d,()=>normal()))}
function coord(B,x){let v=mv(B,x);return v.concat(Array(d-v.length).fill(0))}
function fitcov(fs,ys){let T=tr(fs),A=mm(T,fs);A.forEach((r,i)=>r[i]+=.03);return tr(mm(inv(A).ai,mm(T,ys)))}
let rows=[],quality=[];
for(let s=0;s<3;s++){seed=17191+s;let W=mat(24,d,()=>normal()*1.5),b=Array.from({length:24},()=>normal()*.5),phi=x=>[1,...x,...mv(W,x).map((v,i)=>Math.tanh(v+b[i]))],D=29,source=Array.from({length:16},(_,i)=>train(i%2,"tanh")),held=[];for(let arch of ["tanh","relu"])for(let fam=0;fam<3;fam++)for(let i=0;i<2;i++)held.push(train(fam,arch));
for(let n of [8,16,32]){let banks={raw:[],frameX:[],frameXY:[]},cal={raw:[],frameX:[],frameXY:[]};for(let t of source){let anchors=sample(96),Y=anchors.map(t.fn);for(let j=0;j<3;j++){let x=sample(n),y=x.map(t.fn),frames={raw:mat(d,d,(i,k)=>+(i===k)),frameX:frame(x),frameXY:frame(x.concat(y))};for(let [m,B] of Object.entries(frames)){let F=anchors.map(v=>phi(coord(B,v)));banks[m].push(...fitcov(F,Y));cal[m].push(...F.slice(0,16))}}}
let covs={};for(let [m,ws] of Object.entries(banks)){let C=mat(D,D,(i,j)=>ws.reduce((a,v)=>a+v[i]*v[j],0)/ws.length),scale=cal[m].reduce((a,v)=>a+dot(v,mv(C,v)),0)/cal[m].length;covs[m]=C.map(r=>sc(r,1/scale))}
for(let [i,t] of held.entries()){if(n===8)quality.push({s,i,arch:t.arch,fam:t.fam,error:t.quality});let X=sample(n),Q=sample(80),YQ=Q.map(t.fn),R=orth(),rot=x=>mv(R,x);
for(let regime of ["clean","rotated","rank1","rank1_rotated"]){let isRank=regime.startsWith("rank1"),isRot=regime.endsWith("rotated"),x0=isRank?X.map(v=>[v[0],0,0,0]):X,y0=x0.map(t.fn),x=isRot?x0.map(rot):x0,y=isRot?y0.map(rot):y0,q=isRot?Q.map(rot):Q,yq=isRot?YQ.map(rot):YQ;
let frames={raw:mat(d,d,(i,j)=>+(i===j)),frameX:frame(x),frameXY:frame(x.concat(y))};
for(let [m,B] of Object.entries(frames)){let f=x.map(v=>phi(coord(B,v))),qf=q.map(v=>phi(coord(B,v))),C=covs[m],p=f.map(v=>mv(C,v)),K=mat(n,n,(a,b)=>dot(f[a],p[b])),KQ=mat(q.length,n,(a,b)=>dot(qf[a],p[b])),cands=[];
for(let bw of [.5,2,8]){let k=(a,b)=>Math.exp(-dot(sub(a,b),sub(a,b))/bw),G=mat(n,n,(a,b)=>k(x[a],x[b])),GQ=mat(q.length,n,(a,b)=>k(q[a],x[b]));for(let mix of [0,.25,.5,.75,1]){if(mix===1&&bw!==.5)continue;for(let l of [.003,.03,.3]){let H=mat(n,n,(a,b)=>(1-mix)*G[a][b]+mix*K[a][b]+(a===b?l:0)),{ai,ld}=inv(H),alpha=mm(ai,y),score=n*d*Math.log(Math.max(1e-12,y.reduce((a,v,j)=>a+dot(v,alpha[j]),0)/(n*d)))+d*ld;cands.push({mix,bw,l,alpha,score,pred:()=>mm(mat(q.length,n,(a,b)=>(1-mix)*GQ[a][b]+mix*KQ[a][b]),alpha)})}}}
let best=cs=>cs.reduce((a,b)=>a.score<=b.score?a:b);for(let [method,c] of [[m+"_prior",best(cands.filter(c=>c.mix===1))],[m+"_mix",best(cands)],...(m==="raw"?[["generic",best(cands.filter(c=>c.mix===0))]]:[])]){let pred=c.pred();rows.push({s,i,arch:t.arch,fam:t.fam,n,regime,method,rank:B.length,mix:c.mix,error:err(pred,yq),pred: isRot?pred.map(v=>mv(tr(R),v)):pred})}
}
}
}
}
}
let pairs=new Map;for(let x of rows){let k=[x.s,x.i,x.n,x.regime.replace("_rotated","").replace(/^rotated$/,"clean"),x.method].join("/");if(!x.regime.endsWith("rotated"))pairs.set(k,x.pred);else x.rotationDiscrepancy=err(x.pred,pairs.get(k));}for(let x of rows)delete x.pred;
return{protocol:{seeds:3,source_teachers_per_seed:16,held_teachers_per_seed:12,source_families:[0,1],withheld:2,architecture:"shallow tanh and ReLU MLPs",source_frame_episodes_per_teacher:3,shared_calibration:96,dimension:4,query:80,budgets:[8,16,32],edge:"rank-one input support; full-domain queries"},quality,rows}}
console.log(JSON.stringify(run()));
