// Node.js, no dependencies. Synthetic controls.
function experiment(){
let seed=1;
const random=()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return (seed+.5)/4294967296};
const normal=()=>Math.sqrt(-2*Math.log(random()))*Math.cos(2*Math.PI*random());
const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0);
const mat=(n,m,f)=>Array.from({length:n},(_,i)=>Array.from({length:m},(_,j)=>f(i,j)));
const tr=a=>a[0].map((_,j)=>a.map(r=>r[j]));
const mv=(a,x)=>a.map(r=>dot(r,x));
const mm=(a,b)=>a.map(r=>tr(b).map(c=>dot(r,c)));
const sub=(a,b)=>a.map((x,i)=>x-b[i]);
const mul=(a,s)=>a.map(x=>x*s);
const energy=a=>a.reduce((s,r)=>s+dot(r,r),0);
const nm=(a,b)=>energy(a.map((r,i)=>sub(r,b[i])))/Math.max(1e-12,energy(b));
const mean=x=>x[0].map((_,j)=>x.reduce((s,r)=>s+r[j],0)/x.length);
function orth(a){let v=[];for(let u of a){for(let w of v)u=sub(u,mul(w,dot(u,w)));let n=Math.sqrt(dot(u,u));if(n>1e-9)v.push(mul(u,1/n))}return v}
function inv(a){let n=a.length,b=a.map((r,i)=>r.concat(Array.from({length:n},(_,j)=>+(i===j))));for(let i=0;i<n;i++){let p=i;for(let j=i+1;j<n;j++)if(Math.abs(b[j][i])>Math.abs(b[p][i]))p=j;[b[i],b[p]]=[b[p],b[i]];b[i]=mul(b[i],1/b[i][i]);for(let j=0;j<n;j++)if(j!==i)b[j]=sub(b[j],mul(b[i],b[j][i]))}return b.map(r=>r.slice(n))}
function fit(x,y,l=1e-6){let t=tr(x),a=mm(t,x);a.forEach((r,i)=>r[i]+=l);return tr(mm(inv(a),mm(t,y)))}
function pca(x,k){let mu=mean(x),z=x.map(r=>sub(r,mu)),a=mm(tr(z),z),v=[];for(let j=0;j<k;j++){let u=mat(1,a.length,()=>normal())[0];for(let i=0;i<80;i++){u=mv(a,u);for(let w of v)u=sub(u,mul(w,dot(u,w)));u=mul(u,1/Math.sqrt(dot(u,u)))}v.push(u)}return v}
function cka(x,y){let u=x.map(r=>sub(r,mean(x))),v=y.map(r=>sub(r,mean(y)));return energy(mm(tr(u),v))/Math.sqrt(energy(mm(tr(u),u))*energy(mm(tr(v),v)))}
let categorical=[],ambiguity=[],horizon=[],geometry=[];
for(let s=0;s<3;s++){
seed=500+s;
const d=18,k=6,Q=orth(mat(d,d,()=>normal())),C=Q[0];
const native=mat(d,d,(i,j)=>{if(i<k)return +(j===(i+1)%k);return i===j?0.9:0});
const A=mm(tr(Q),mm(native,Q));
function sample(n){return mat(n,d,(_,j)=>j<k?(random()<.5?-1:1):8*normal()).map(x=>mv(tr(Q),x))}
let train=sample(500),test=sample(200),pc=pca(train,k),future=[C];
for(let i=1;i<k;i++)future.push(mv(tr(A),future[i-1]));
let current=orth([C,...pc]).slice(0,k);
for(let [method,W] of [["pca",pc],["current_output_plus_pca",current],["future_output",future]]){
let x=train.map(h=>mv(W,h)),z=train.map(h=>mv(W,mv(A,h))),F=fit(x,z),read=fit(x,train.map(h=>[dot(C,h)]));
let correct=0,exact=0,n=0;
for(let h of test){let a=h,b=mv(W,h),ok=true;for(let t=0;t<12;t++){let y=dot(C,a)>0,p=mv(read,b)[0]>0;correct+=+(y===p);n++;ok=ok&&y===p;a=mv(A,a);b=mv(F,b)}exact+=+ok}
categorical.push({s,method,cka:cka(test,test.map(h=>mv(W,h))),behavior:correct/n,trajectory:exact/test.length});
}
let passive=mat(100,2,(_,j)=>j===0?normal():0),edits=mat(100,2,()=>normal()),held=mat(100,2,()=>normal());
for(let sign of [-1,1]){
let a=[[.7,.8*sign],[0,.6]],target=held.map(x=>mv(a,x)),p=fit(passive,passive.map(x=>mv(a,x))),all=passive.concat(edits),q=fit(all,all.map(x=>mv(a,x)));
ambiguity.push({s,sign,passive_train:nm(passive.map(x=>mv(p,x)),passive.map(x=>mv(a,x))),passive_edit:nm(held.map(x=>mv(p,x)),target),intervention_edit:nm(held.map(x=>mv(q,x)),target)});
}
for(let gain of [.8,.98,1.02,1.1])for(let steps of [1,6,24,64])horizon.push({s,gain,steps,nmse:Math.pow(Math.pow((gain+.005)/gain,steps)-1,2)});
let families=Array.from({length:4},(_,f)=>[[.2+.13*f,.4],[-.25,.3+.07*f]]);
function make(f){
let R=orth(mat(2,2,()=>normal())),A=mm(tr(R),mm(families[f],R)),c=R[0],W=[c,mv(tr(A),c)],raw=orth(W);
if(random()<.5)raw[1]=mul(raw[1],-1);
return {f,A,c,W,raw,x:mat(100,2,()=>normal())};
}
let donors=[0,1,2].flatMap(f=>[make(f),make(f),make(f)]),recipients=[0,1,2,3].flatMap(f=>[make(f),make(f)]);
for(let basis of ["raw","W"]){
function learn(ts){let x=[],y=[];for(let t of ts)for(let h of t.x){x.push(mv(t[basis],h));y.push(mv(t[basis],mv(t.A,h)))}return fit(x,y)}
let global=learn(donors);
for(let t of recipients){
let same=donors.filter(d=>d.f===t.f),models=[["global",global],["local",learn([{...t,x:t.x.slice(0,8)}])]];
if(same.length)models.push(["family",learn(same)]);
for(let [model,F] of models){let pred=[],target=[];for(let h of t.x.slice(8)){let a=h,b=mv(t[basis],h);for(let i=0;i<12;i++){a=mv(t.A,a);b=mv(F,b);target.push([dot(t.c,a)]);pred.push([b[0]])}}geometry.push({s,family:t.f,heldout:t.f===3,basis,model,nmse:nm(pred,target)})}
}
}
}
return {categorical,ambiguity,horizon,geometry};
}
console.log(JSON.stringify(experiment(),null,2));
