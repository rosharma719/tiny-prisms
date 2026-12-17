// Query subset selection and unlabeled action alignment.
function alignmentPilot(){
 const R=n=>Array.from({length:n},(_,i)=>i),mean=x=>x.reduce((a,b)=>a+b,0)/x.length;
 function rng(s){return()=>{s=(Math.imul(s,1664525)+1013904223)>>>0;return(s+.5)/4294967296}}
 function shuffle(a,r){a=a.slice();for(let i=a.length-1;i>0;i--){const j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]]}return a}
 function f(b,a){if(a<3)return b^(1<<a);if(a===3)return((b<<1)|(b>>2))&7;if(a===4)return(b&4)|((b&1)<<1)|((b&2)>>1);if(a===5)return b^((b&3)===3?4:0);return b^((b&5)===5?2:0)}
 function world(seed,mode,acts){const r=rng(seed),ids=shuffle(R(64),r),inv=R(64);ids.forEach((id,s)=>inv[id]=s);const T=R(64).map(id=>acts.map(a=>{const s=inv[id],n=s>>3;return ids[8*((n+(mode==="clock"?1:mode==="action-clock"?a+1:0))%8)+f(s&7,a)]}));return{T,ids,inv,acts}}
 function words(n,d){let w=[[]];for(let i=0;i<d;i++)w=w.flatMap(p=>R(n).map(a=>[...p,a]));return w}
 const apply=(T,s,w)=>w.reduce((x,a)=>T[x][a],s);
 function code(T,s,ws){return ws.map(w=>{const m=new Map;return w.map(seq=>{const t=apply(T,s,seq);if(!m.has(t))m.set(t,m.size);return m.get(t)}).join(",")}).join("|")}
 function codes(T,ws){return R(64).map(s=>code(T,s,ws))}
 function entropy(cs){const m=new Map;for(const c of cs)m.set(c,(m.get(c)||0)+1);return [...m.values()].reduce((z,n)=>z-n/cs.length*Math.log2(n/cs.length),0)}
 function perms(a){return a.length===0?[[]]:a.flatMap((x,i)=>perms(a.filter((_,j)=>i!==j)).map(p=>[x,...p]))}
 const budget=[];
 for(const mode of ["persistent","clock","action-clock"])for(const strategy of ["random","greedy"]){
  const runs=R(8).map(seed=>{
   const acts=shuffle(R(6),rng(12+seed)),A=world(222+seed,mode,acts),B=world(779+seed,mode,acts),r=rng(900+seed),group=shuffle(R(8),r).slice(0,4),train=A.ids.filter((_,s)=>group.includes(s>>3)),pool=[...words(6,1),...words(6,2)],chosen=[],res=[];
   function ws(p){return [p.filter(w=>w.length===1),p.filter(w=>w.length===2)]}
   for(let i=0;i<16;i++){
    let k=Math.floor(r()*pool.length);
    if(strategy==="greedy"){
     let best=-Infinity;const order=shuffle(R(pool.length),r);
     for(const j of order){const c=train.map(s=>code(A.T,s,ws([...chosen,pool[j]]))),v=entropy(c);if(v>best+1e-10){best=v;k=j}}
    }
    chosen.push(pool.splice(k,1)[0]);if(![2,4,6,8,12,16].includes(chosen.length))continue;
    const X=codes(A.T,ws(chosen)),Y=codes(B.T,ws(chosen)),lookup=new Map;for(const s of train){if(!lookup.has(X[s]))lookup.set(X[s],[]);lookup.get(X[s]).push(s)}
    const acc=mean(R(64).map(s=>{const hit=lookup.get(Y[s]);return hit?mean(hit.map(t=>+((A.inv[t]&7)===(B.inv[s]&7)))):0}));
    res.push({k:chosen.length,classes:new Set(Y).size,accuracy:acc});
   }return res
  });
  budget.push({mode,strategy,rows:runs[0].map((row,i)=>({k:row.k,classes:mean(runs.map(r=>r[i].classes)),accuracy:mean(runs.map(r=>r[i].accuracy))}))})
 }
 const permutations=perms(R(6)),alignment=[];
 // Compare code histograms after trying every permutation, using unlabeled state populations.
 for(const depth of [1,2])for(const mode of ["persistent","clock","action-clock"])for(const variant of ["same","missing-nonlinear","different-nonlinear"]){
  const rs=R(4).map(seed=>{
   const A=world(321+seed,mode,shuffle(R(6),rng(11+seed))),acts=variant==="same"?R(6):variant==="missing-nonlinear"?[0,1,2,3,4,0]:[0,1,2,3,4,6],B=world(691+seed,mode,shuffle(acts,rng(67+seed)));
   const ws=R(depth).map(i=>words(6,i+1)),X=codes(A.T,ws),hist=new Map;for(const c of X)hist.set(c,(hist.get(c)||0)+1);
   let best=-1,winners=[];
   for(const p of permutations){const T=B.T.map(row=>p.map(j=>row[j])),Y=codes(T,ws),h=new Map;for(const c of Y)h.set(c,(h.get(c)||0)+1);let overlap=0;for(const [c,n] of h)overlap+=Math.min(n,hist.get(c)||0);if(overlap>best){best=overlap;winners=[]}if(overlap===best)winners.push({p,Y})}
   const correct=winners.filter(({p})=>p.every((j,i)=>B.acts[j]===A.acts[i])).length;
   const accuracy=mean(winners.map(({Y})=>mean(R(64).map(s=>{const hits=R(64).filter(t=>X[t]===Y[s]);return hits.length?mean(hits.map(t=>+((A.inv[t]&7)===(B.inv[s]&7)))):0}))));
   return{overlap:best/64,ties:winners.length,correct_mapping_fraction:correct/winners.length,semantic_accuracy:accuracy}
  });alignment.push({depth,mode,variant,mean:Object.fromEntries(Object.keys(rs[0]).map(k=>[k,mean(rs.map(r=>r[k]))]))})
 }
 return{budget,alignment};
}
console.log(JSON.stringify(alignmentPilot(), null, 2));
