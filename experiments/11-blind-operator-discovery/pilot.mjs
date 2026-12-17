// Blind equality fingerprints. Run: node pilot.mjs > results.json
function blindPilot(){
 const R=n=>Array.from({length:n},(_,i)=>i),mean=x=>x.reduce((a,b)=>a+b,0)/x.length;
 function rng(s){return()=>{s=(Math.imul(s,1664525)+1013904223)>>>0;return(s+.5)/4294967296}}
 function shuffle(a,r){a=a.slice();for(let i=a.length-1;i>0;i--){const j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]]}return a}
 function f(b,a){if(a<3)return b^(1<<a);if(a===3)return((b<<1)|(b>>2))&7;if(a===4)return(b&4)|((b&1)<<1)|((b&2)>>1);return b^((b&3)===3?4:0)}
 function world(seed,mode,acts){const r=rng(seed),ids=shuffle(R(64),r),inv=R(64);ids.forEach((id,s)=>inv[id]=s);const T=R(64).map(id=>acts.map(a=>{const s=inv[id],n=s>>3;return ids[8*((n+(mode==="clock"?1:mode==="action-clock"?a+1:0))%8)+f(s&7,a)]}));return{T,ids,inv}}
 function words(n,d){let w=[[]];for(let i=0;i<d;i++)w=w.flatMap(p=>R(n).map(a=>[...p,a]));return w}
 const apply=(T,s,w)=>w.reduce((x,a)=>T[x][a],s);
 function code(T,s,ws,eq){return(eq?ws:[ws.flat()]).map(w=>{const m=new Map;return w.map(seq=>{const t=apply(T,s,seq);if(!m.has(t))m.set(t,m.size);return m.get(t)}).join(",")}).join("|")}
 function maj(a){const m=new Map;for(const x of a)m.set(x,(m.get(x)||0)+1);return [...m].sort((a,b)=>b[1]-a[1])[0]?.[0]}
 function exact(seed,mode,acts,depth,eq){
  const {T,ids,inv}=world(seed,mode,acts),ws=R(depth+1).map(d=>words(acts.length,d)),C=R(64).map(s=>code(T,s,ws,eq)),r=rng(seed+700),g=shuffle(R(8),r),train=ids.filter((_,s)=>g.slice(0,4).includes(s>>3)),test=ids.filter((_,s)=>g.slice(4).includes(s>>3)),cl=new Map;
  for(const s of train){if(!cl.has(C[s]))cl.set(C[s],[]);cl.get(C[s]).push(s)}
  const read=new Map([...cl].map(([k,ss])=>[k,maj(ss.map(s=>inv[s]&7))])),next=new Map([...cl].map(([k,ss])=>[k,acts.map((_,a)=>maj(ss.map(s=>C[T[s][a]])))]));
  const o={classes:new Set(C).size,coverage:mean(test.map(s=>+cl.has(C[s]))),decode:mean(test.map(s=>+(read.get(C[s])===(inv[s]&7)))),consistency:mean(train.flatMap(s=>acts.map((_,a)=>+(next.get(C[s])[a]===C[T[s][a]]))))};
  for(const l of [1,8]){const seqs=l===1?words(acts.length,1):R(64).map(()=>R(l).map(()=>Math.floor(r()*acts.length)));let e=0,b=0,n=0;for(const s of test)for(const w of seqs){let k=C[s];for(const a of w)k=next.get(k)?.[a];const t=apply(T,s,w);e+=+(read.get(k)===(inv[t]&7));b+=+(k===C[t]);n++}o["exact"+l]=e/n;o["abstract"+l]=b/n}return o
 }
 const avg=rs=>Object.fromEntries(Object.keys(rs[0]).map(k=>[k,mean(rs.map(r=>r[k]))]));
 const ex=[];for(const mode of ["persistent","clock","action-clock"])for(const [name,acts] of [["flips",[0,1,2]],["affine",[0,1,2,3,4]],["full",[0,1,2,3,4,5]]])for(const depth of [1,2,3])for(const eq of [true,false])ex.push({mode,actions:name,depth,eq,mean:avg(R(4).map(i=>exact(111+i,mode,acts,depth,eq)))});
 function gaussian(r){return Math.sqrt(-2*Math.log(r()))*Math.cos(2*Math.PI*r())}
 function dist(x,y){let d=0;for(let i=0;i<x.length;i++)d+=(x[i]-y[i])**2;return d}
 function observe(T,ws,seed,sigma,reps){
  const r=rng(seed),dim=12,scale=sigma/Math.sqrt(reps),emb=R(64).map(()=>R(dim).map(()=>gaussian(r))),obs=s=>emb[s].map(x=>x+scale*gaussian(r));
  const cal=R(512).map(()=>{const s=Math.floor(r()*64);return dist(obs(s),obs(s))}).sort((a,b)=>a-b),thr=cal[Math.floor(.99*cal.length)],len=ws.reduce((z,w)=>z+w.length*(w.length-1)/2,0),fp=[],truth=[];let tp=0,p=0,tn=0,n=0;
  for(let s=0;s<64;s++){const x=new Uint32Array(Math.ceil(len/32)),y=new Uint32Array(x.length);let k=0;for(const w of ws){const ends=w.map(seq=>apply(T,s,seq)),o=ends.map(obs);for(let i=0;i<o.length;i++)for(let j=i+1;j<o.length;j++,k++){const same=ends[i]===ends[j],hit=dist(o[i],o[j])<=thr;if(hit)x[k>>>5]|=1<<(k&31);if(same)y[k>>>5]|=1<<(k&31);if(same){p++;tp+=+hit}else{n++;tn+=+!hit}}}fp.push(x);truth.push(y)}return{fp,truth,tpr:tp/p,tnr:tn/n}
 }
 function pop(x){x=x-((x>>>1)&0x55555555);x=(x&0x33333333)+((x>>>2)&0x33333333);return(((x+(x>>>4))&0x0f0f0f0f)*0x01010101)>>>24}
 function align(A,B,sa,sb){let acc=0,ties=0;for(let s=0;s<64;s++){let best=Infinity,k=0,t=0;for(let i=0;i<64;i++){let d=0;for(let j=0;j<A[i].length;j++)d+=pop(A[i][j]^B[s][j]);if(d<best){best=d;k=0;t=0}if(d===best){t++;k+=+((sa[i]&7)===(sb[s]&7))}}acc+=k/t;ties+=t}return{top1:acc/64,ties:ties/64}}
 const noisy=[];for(const depth of [1,2,3])for(const sigma of [.05,.25,.5,1])for(const reps of [1,4]){
  const ws=R(depth).map(i=>{const w=words(6,i+1);return w.length>36?shuffle(w,rng(42+i)).slice(0,36):w}),rs=[];
  for(let seed=0;seed<4;seed++){const acts=shuffle(R(6),rng(seed+222)),a=world(221+seed,"clock",acts),b=world(761+seed,"clock",acts),A=observe(a.T,ws,1900+seed,sigma,reps),B=observe(b.T,ws,3000+seed,sigma,reps),z=align(A.fp,B.fp,a.inv,b.inv),o=align(A.truth,B.truth,a.inv,b.inv);rs.push({...z,oracle:o.top1,tpr:(A.tpr+B.tpr)/2,tnr:(A.tnr+B.tnr)/2})}
  noisy.push({depth,sigma,reps,words:ws.reduce((z,w)=>z+w.length,0),mean:avg(rs)})
 }
 return{exact:ex,noisy,seeds:4};
}
console.log(JSON.stringify(blindPilot(), null, 2));
