function run(){
let seed=1;const rnd=()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return(seed+.5)/4294967296},normal=()=>Math.sqrt(-2*Math.log(rnd()))*Math.cos(2*Math.PI*rnd());const mat=(n,m,f)=>Array.from({length:n},(_,i)=>Array.from({length:m},(_,j)=>f(i,j))),dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0),tr=a=>a[0].map((_,j)=>a.map(r=>r[j])),mv=(a,x)=>a.map(r=>dot(r,x)),mm=(a,b)=>{let t=tr(b);return a.map(r=>t.map(c=>dot(r,c)))},sub=(a,b)=>a.map((x,i)=>x-b[i]),add=(a,b)=>a.map((x,i)=>x+b[i]),sc=(a,s)=>a.map(x=>x*s),en=a=>a.reduce((s,r)=>s+dot(r,r),0),err=(p,y)=>en(p.map((v,i)=>sub(v,y[i])))/Math.max(en(y),1e-12);
function inv(a){let n=a.length,b=a.map((r,i)=>r.concat(Array.from({length:n},(_,j)=>+(i===j))));for(let i=0;i<n;i++){let p=i;for(let j=i+1;j<n;j++)if(Math.abs(b[j][i])>Math.abs(b[p][i]))p=j;[b[i],b[p]]=[b[p],b[i]];let z=b[i][i];if(Math.abs(z)<1e-13)throw Error("singular");for(let j=0;j<2*n;j++)b[i][j]/=z;for(let j=0;j<n;j++)if(j!==i){let c=b[j][i];for(let k=0;k<2*n;k++)b[j][k]-=c*b[i][k]}}return b.map(r=>r.slice(n))}
function adam(p){let m=p.map(()=>0),v=p.map(()=>0),t=0;return(g,lr)=>{t++;for(let i=0;i<p.length;i++){m[i]=.9*m[i]+.1*g[i];v[i]=.999*v[i]+.001*g[i]*g[i];p[i]-=lr*(m[i]/(1-.9**t))/(Math.sqrt(v[i]/(1-.999**t))+1e-8)}}}
const d=4,h=12,stride=2*d+1,sample=n=>mat(n,d,()=>2*rnd()-1);
const families=[x=>[Math.tanh(2*x[0]),Math.tanh(2*x[1]),Math.tanh(2*(x[0]-x[2]))],x=>[Math.sin(3*x[0]),Math.cos(3*x[1]),Math.sin(2*(x[1]+x[3]))],x=>[x[0]*x[1],x[2]*Math.tanh(3*x[0]),x[1]*x[3]]];
function teacher(fam,arch){let A=mat(d,3,()=>normal()*.5),truth=x=>mv(A,families[fam](x)),X=sample(192),Y=X.map(truth),p=Array.from({length:h*stride+d},()=>normal()*.4),up=adam(p),act=arch==="tanh"?Math.tanh:x=>Math.max(0,x),der=arch==="tanh"?z=>1-z*z:z=>+(z>0);
function hidden(x){return Array.from({length:h},(_,j)=>act(dot(p.slice(j*stride,j*stride+d),x)+p[j*stride+d]))}
function partial(x,ids){let z=hidden(x),v=p.slice(h*stride);for(let j of ids)for(let c=0;c<d;c++)v[c]+=z[j]*p[j*stride+d+1+c];return v}
let ids=Array.from({length:h},(_,i)=>i),fn=x=>partial(x,ids);
for(let t=0;t<750;t++){let g=p.map(()=>0);for(let b=0;b<4;b++){let i=Math.floor(rnd()*X.length),x=X[i],z=hidden(x),e=sc(sub(fn(x),Y[i]),.25);for(let c=0;c<d;c++)g[h*stride+c]+=e[c];for(let j=0;j<h;j++){let o=j*stride,u=der(z[j])*dot(e,p.slice(o+d+1,o+stride));for(let k=0;k<d;k++){g[o+k]+=u*x[k];g[o+d+1+k]+=e[k]*z[j]}g[o+d]+=u}}up(g,.016)}
const q=sample(96),mag=ids.slice().sort((a,b)=>dot(p.slice(b*stride,b*stride+stride),p.slice(b*stride,b*stride+stride))-dot(p.slice(a*stride,a*stride+stride),p.slice(a*stride,a*stride+stride))),path=ids.slice().sort((a,b)=>score(b)-score(a));function score(i){let o=i*stride;return dot(p.slice(o,o+d+1),p.slice(o,o+d+1))*dot(p.slice(o+d+1,o+stride),p.slice(o+d+1,o+stride))}
return{fn,partial,mag,path,ids,arch,fam,quality:err(q.map(fn),q.map(truth))}
}
function residual(xs,ys,q,base){let r=ys.map((y,i)=>sub(y,base(xs[i]))),best=null;for(let bw of [.4,1.5,5])for(let l of [.003,.03,.3]){let k=(a,b)=>Math.exp(-dot(sub(a,b),sub(a,b))/bw),K=mat(xs.length,xs.length,(i,j)=>k(xs[i],xs[j])+(i===j?l:0)),ai=inv(K),alpha=mm(ai,r),score=alpha.reduce((s,v,i)=>s+dot(v,v)/(ai[i][i]**2),0);if(!best||score<best.score)best={score,k,alpha}}return q.map(v=>add(base(v),mv(tr(best.alpha),xs.map(u=>best.k(v,u)))))}
const zero=x=>Array(d).fill(0);let rows=[],quality=[];
for(let s=0;s<3;s++){seed=90119+s;let bank=[];for(let arch of ["tanh","relu"])for(let fam=0;fam<3;fam++)for(let j=0;j<3;j++){let t=teacher(fam,arch);bank.push(t);quality.push({s,arch,fam,j,error:t.quality})}
for(let i=0;i<bank.length;i++){let t=bank[i],wrong=bank.find((u,j)=>u.arch===t.arch&&u.fam===t.fam&&i!==j),x=sample(64),y=x.map(t.fn),q=sample(96),yq=q.map(t.fn),random=t.ids.slice();for(let j=random.length-1;j>0;j--){let k=Math.floor(rnd()*(j+1));[random[j],random[k]]=[random[k],random[j]]}
for(let budget of [16,32,64]){
rows.push({s,i,arch:t.arch,fam:t.fam,budget,method:"behavior",n:budget,words:budget*d,error:err(residual(x.slice(0,budget),y.slice(0,budget),q,zero),yq)});
for(let count of [2,4,8]){let words=d+count*stride+2,n=Math.floor((budget*d-words)/d);if(n<4)continue;
for(let [method,u,ids] of [["magnitude",t,t.mag],["path_norm",t,t.path],["random",t,random],["wrong_teacher",wrong,wrong.mag]]){let base=v=>u.partial(v,ids.slice(0,count)),e=err(q.map(base),yq),r=err(residual(x.slice(0,n),y.slice(0,n),q,base),yq);rows.push({s,i,arch:t.arch,fam:t.fam,budget,method:method+"_prune",count,n:0,words,error:e},{s,i,arch:t.arch,fam:t.fam,budget,method:method+"_residual",count,n,words:words+n*d,error:r})}
rows.push({s,i,arch:t.arch,fam:t.fam,budget,method:"behavior_same_outputs",count,n,words:n*d,error:err(residual(x.slice(0,n),y.slice(0,n),q,zero),yq)})
}
}
}
}
return{protocol:{seeds:3,teachers:54,architectures:["tanh","relu"],hidden_width:12,dimension:4,teacher_steps:750,query:96,budgets:"32-bit scalar words, output vectors d words, partial unit 2d+1 words, bias d plus two metadata words; common known inputs not charged"},quality,rows}}
console.log(JSON.stringify(run()));
