// Node.js, no dependencies. Synthetic counterexamples and state/operator transfer.
function experiment(){
let seed=1;
const rnd=()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return(seed+.5)/4294967296};
const normal=()=>Math.sqrt(-2*Math.log(rnd()))*Math.cos(2*Math.PI*rnd());
const mat=(n,m,f)=>Array.from({length:n},(_,i)=>Array.from({length:m},(_,j)=>f(i,j)));
const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0);
const tr=a=>a[0].map((_,j)=>a.map(r=>r[j]));
const mv=(a,x)=>a.map(r=>dot(r,x));
const mm=(a,b)=>{let t=tr(b);return a.map(r=>t.map(c=>dot(r,c)))};
const sub=(a,b)=>a.map((x,i)=>x-b[i]);
const add=(a,b)=>a.map((x,i)=>x+b[i]);
const sc=(a,s)=>a.map(x=>x*s);
const energy=a=>a.reduce((s,r)=>s+dot(r,r),0);
const nm=(a,b)=>energy(a.map((r,i)=>sub(r,b[i])))/Math.max(1e-12,energy(b));
const mean=x=>x[0].map((_,j)=>x.reduce((s,r)=>s+r[j],0)/x.length);
const eye=n=>mat(n,n,(i,j)=>+(i===j));
function orth(a){let q=[];for(let u of a){for(let w of q)u=sub(u,sc(w,dot(u,w)));let n=Math.sqrt(dot(u,u));if(n>1e-8)q.push(sc(u,1/n))}return q}
function inv(a){let n=a.length,b=a.map((r,i)=>r.concat(eye(n)[i]));for(let i=0;i<n;i++){let p=i;for(let j=i+1;j<n;j++)if(Math.abs(b[j][i])>Math.abs(b[p][i]))p=j;[b[i],b[p]]=[b[p],b[i]];if(Math.abs(b[i][i])<1e-13)throw Error("singular");b[i]=sc(b[i],1/b[i][i]);for(let j=0;j<n;j++)if(j!==i)b[j]=sub(b[j],sc(b[i],b[j][i]))}return b.map(r=>r.slice(n))}
function fit(x,y,l=.01,prior=null){let t=tr(x),a=mm(t,x),b=mm(t,y);a.forEach((r,i)=>r[i]+=l);if(prior)b=b.map((r,i)=>add(r,sc(tr(prior)[i],l)));return tr(mm(inv(a),b))}
function pca(x,k){let mu=mean(x),z=x.map(r=>sub(r,mu)),a=mm(tr(z),z),v=[];for(let j=0;j<k;j++){let u=mat(1,a.length,()=>normal())[0];for(let i=0;i<90;i++){u=mv(a,u);for(let w of v)u=sub(u,sc(w,dot(u,w)));let n=Math.sqrt(dot(u,u));if(n<1e-13)throw Error("rank");u=sc(u,1/n)}v.push(u)}return v}
function cka(x,y){let mx=mean(x),my=mean(y),u=x.map(r=>sub(r,mx)),v=y.map(r=>sub(r,my));return energy(mm(tr(u),v))/Math.sqrt(energy(mm(tr(u),u))*energy(mm(tr(v),v)))}
const weight=[],spectral=[],coordinates=[],pooling=[],factorization=[],transfer=[],state=[],similarity=[];
const th=x=>+(x>=0);
for(let s=0;s<5;s++){
seed=900+s;
let xs=mat(1000,2,()=>normal());
for(let scale of [.1,1,10]){let w=[scale,1e-4/scale];weight.push({s,method:"rescale",scale,weight_nmse:nm([w],[[1,1e-4]]),agreement:xs.filter(x=>th(w[0]*w[1]*x[0])===th(1e-4*x[0])).length/xs.length})}
for(let e of [.00001,.0001,.0002]){let w=[1,.0001-e];weight.push({s,method:"perturb",epsilon:e,weight_nmse:nm([w],[[1,.0001]]),agreement:xs.filter(x=>th(w[1]*x[0])===th(.0001*x[0])).length/xs.length})}
let x=mat(1000,2,()=>rnd()<.5?-1:1);
for(let e of [.1,.01,.001]){let y=x.map(a=>[a[0],e*a[1]]),z=x.map(a=>[a[0],0]),correct=x.filter(a=>a[1]>0).length; spectral.push({s,epsilon:e,spectral_fraction:1/(1+e*e),score_nmse:nm(z,y),decision_agreement:(1000+correct)/2000,whole_trajectory_agreement:correct/1000})}
let d=12,Q=orth(mat(d,d,()=>normal())),A=mat(d,d,(i,j)=>j===(i+1)%d?.85:0),B=mm(tr(Q),mm(A,Q)),h=mat(500,d,()=>normal());
for(let [name,F,H] of [["sparse",A,h],["rotated",B,h.map(x=>mv(tr(Q),x))]]){let top=F.map(r=>r.map(Math.abs).sort((a,b)=>b-a)[0]);let sparse=F.map((r,i)=>r.map(v=>Math.abs(v)===top[i]?v:0));coordinates.push({s,name,cka:cka(h,H),one_entry_per_row_nmse:nm(H.map(x=>mv(sparse,x)),H.map(x=>mv(F,x)))})}
// Pooling collision: order-sensitive composition; same unordered operation tokens.
const op=[x=>x+1,x=>2*x,x=>x*x];
for(let i=0;i<3;i++)for(let j=i+1;j<3;j++){let h=Array.from({length:100},()=>normal()),a=h.map(x=>[op[j](op[i](x))]),b=h.map(x=>[op[i](op[j](x))]);let avg=a.map((v,k)=>[(v[0]+b[k][0])/2]);pooling.push({s,pair:[i,j],pooled_error:nm(avg.concat(avg),a.concat(b)),ordered_error:0})}
// Known routing positive control: primitive-specific tanh biases fitted from traces.
const p=mat(5,4,()=>.35*normal()),apply=(x,j)=>x.map((v,i)=>Math.tanh(v+p[j][i])),pairs=[[0,1],[1,2],[2,3],[3,0]];
let traces=pairs.flatMap(pair=>mat(80,4,()=>normal()).map(x=>{let z=apply(x,pair[0]);return{pair,x,z,y:apply(z,pair[1])}}));
let lib=mat(5,4,()=>0);
for(let j=0;j<4;j++){let diffs=[];for(let r of traces)for(let i=0;i<2;i++)if(r.pair[i]===j){let a=i?r.z:r.x,b=i?r.y:r.z;diffs.push(b.map((v,k)=>Math.atanh(v)-a[k]))}lib[j]=mean(diffs)}
for(let [split,pair] of [["familiar",[0,1]],["new_combination",[0,2]],["new_primitive",[4,1]]]){
let sx=mat(8,4,()=>normal()),sy=sx.map(x=>apply(apply(x,pair[0]),pair[1])),qx=mat(200,4,()=>normal()),qy=qx.map(x=>apply(apply(x,pair[0]),pair[1]));
let feat=x=>[1,...x,...x.map(Math.tanh)],glob=fit(sx.map(feat),sy,.1),known=(x,l)=>pair.reduce((z,j)=>z.map((v,i)=>Math.tanh(v+l[j][i])),x),adapt=lib.map(r=>r.slice());
if(pair.includes(4))adapt[4]=mean(sx.map(x=>apply(x,4).map((v,j)=>Math.atanh(v)-x[j])));
for(let [method,predict] of [["global_task_regression",x=>mv(glob,feat(x))],["factorized_known_labels",x=>known(x,lib)],["factorized_with_primitive_trace_support",x=>known(x,adapt)]])factorization.push({s,split,method,nmse:nm(qx.map(predict),qy)});
}
// Recurrent systems: four-dimensional core embedded in dense orthogonal 32/40-D coordinates.
// Same-task recipient has different nuisance dynamics and realization; cross-width recipient uses
// a fixed-gate update implementation. Related and different tasks change core law.
const k=4,u=3,H=10;
const A0=mat(k,k,(i,j)=>(i===j?.48:0)+.08*normal()),B0=mat(k,6,()=>.23*normal());
const phi=x=>[...x,...x.map(Math.tanh)];
function make(regime){
let width=regime==="cross_width_gated"?40:32,Q=orth(mat(width,width,()=>normal())),A=A0.map(r=>r.slice()),B=B0.map(r=>r.slice());
if(regime==="related")A=A.map((r,i)=>r.map((v,j)=>v+(i===j?.26:0)+.035*normal()));
if(regime==="different"){A=mat(k,k,(i,j)=>(i===j?.3:0)+.16*normal());B=mat(k,6,()=>.45*normal())}
let N=mat(width-k,u,()=>1.2*normal()),R=mat(width-k,width-k,(i,j)=>i===j?.65:0);
let enc=z=>mv(tr(Q),z),dec=h=>mv(Q,h);
function advance(h,input){
let raw=dec(h),z=raw.slice(0,k),n=raw.slice(k),f=phi(input);
let target=add(mv(A,z),mv(B,f));
if(regime==="cross_width_gated"){let candidate=target.map((v,i)=>(v-.3*z[i])/.7);target=add(sc(z,.3),sc(candidate,.7))}
let nuisance=add(mv(R,n),mv(N,input)).map(Math.tanh);
return enc(target.concat(nuisance));
}
return {width,A,B,enc,dec,advance,out:h=>dec(h).slice(0,k)};
}
const donor=make("donor");
const regimes=["same","cross_width_gated","related","different"];
function examples(tapes,t){return tapes.flatMap(tape=>{let h=Array(t.width).fill(0),rows=[];for(let i=0;i<tape.length;i++){let input=tape[i],next=t.advance(h,input);if(i>=4)rows.push({h,input,next,y:t.out(h),yn:t.out(next)});h=next}return rows})}
const tapes=n=>Array.from({length:n},()=>mat(14,u,()=>normal()));
let anchors=tapes(40),testTapes=tapes(25),donorRows=examples(anchors,donor);
let donorP=pca(donorRows.map(r=>r.h),k);
// Functional coordinates are fitted from state to outputs on training data only.
// In this synthetic system output reads the whole core: this is a favorable qualification.
let donorF=fit(donorRows.map(r=>r.h),donorRows.map(r=>r.y),.03);
let donorOp=fit(donorRows.map(r=>[...mv(donorF,r.h),...phi(r.input)]),donorRows.map(r=>mv(donorF,r.next)),.03);
for(let regime of regimes){
let recipient=make(regime),rr=examples(anchors,recipient),test=examples(testTapes,recipient),support=rr.slice(0,24),allX=rr.map(r=>r.h);
let recipP=pca(allX,k),recipF=fit(allX,rr.map(r=>r.y),.03);
let dP=fit(allX,donorRows.map(r=>mv(donorP,r.h)),.03),dF=fit(allX,donorRows.map(r=>mv(donorF,r.h)),.03);
similarity.push({s,regime,cka:cka(donorRows.map(r=>r.h),allX)});
for(let [method,W] of [["recipient_pca",recipP],["donor_pca",dP],["donor_functional",dF],["recipient_functional",recipF]]){
let read=fit(support.map(r=>mv(W,r.h)),support.map(r=>r.y),.01);
state.push({s,regime,method,nmse:nm(test.map(r=>mv(read,mv(W,r.h))),test.map(r=>r.y))});
}
// Operator transfer uses recipient-specific functional coordinates; donor prior and frozen
// input operator are tested separately at fixed support budget.
let W=recipF,read=fit(rr.map(r=>mv(W,r.h)),rr.map(r=>r.y),.0001);
let X=support.map(r=>[...mv(W,r.h),...phi(r.input)]),Y=support.map(r=>mv(W,r.next));
let frozenB=donorOp.map(r=>r.slice(k)),Xs=X.map(r=>r.slice(0,k)),res=Y.map((y,i)=>sub(y,mv(frozenB,X[i].slice(k))));
let frozenA=fit(Xs,res,.03),freezeInput=frozenA.map((r,i)=>r.concat(frozenB[i]));
let models=[["local",fit(X,Y,.03)],["local_strong",fit(X,Y,1)],["donor_prior",fit(X,Y,1,donorOp)],["frozen_input",freezeInput],["frozen_all",donorOp]];
const editSpecs=testTapes.map(()=>({j:Math.floor(rnd()*k),delta:.8*normal()}));
for(let [method,F] of models){
let ordinary=[],truth=[],edited=[],editTruth=[];
for(let ti=0;ti<testTapes.length;ti++){let tape=testTapes[ti],h=Array(recipient.width).fill(0);for(let i=0;i<4;i++)h=recipient.advance(h,tape[i]);let z=mv(W,h);
let raw=recipient.dec(h);raw[editSpecs[ti].j]+=editSpecs[ti].delta;let eh=recipient.enc(raw),ez=mv(W,eh);
for(let i=4;i<tape.length;i++){let input=tape[i];h=recipient.advance(h,input);z=mv(F,[...z,...phi(input)]);ordinary.push(mv(read,z));truth.push(recipient.out(h));eh=recipient.advance(eh,input);ez=mv(F,[...ez,...phi(input)]);edited.push(mv(read,ez));editTruth.push(recipient.out(eh))}
}
transfer.push({s,regime,method,ordinary:nm(ordinary,truth),intervention:nm(edited,editTruth)});
}
}
}
return{protocol:{seeds:5,scope:"synthetic counterexamples and transfer qualification; no trained RNN/GRU checkpoints; no direct Theta comparison"},weight,spectral,coordinates,pooling,factorization,state,transfer,similarity};
}
console.log(JSON.stringify(experiment(),null,2));
