// Costed synthetic access-model separation.
function costPilot(){
 const range=n=>Array.from({length:n},(_,i)=>i),mean=a=>a.reduce((x,y)=>x+y,0)/a.length;
 function rng(s){return()=>{s=(Math.imul(s,1664525)+1013904223)>>>0;return(s+.5)/4294967296}}
 function shuffle(a,r){a=a.slice();for(let i=a.length-1;i>0;i--){const j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]]}return a}
 const rows=[];
 for(const H of [8,12,16,20]){
  const trials=[];
  for(let i=0;i<256;i++){
   const r=rng(1234+H*19+i),key=range(H).map(()=>+(r()>.5)),perm=shuffle(range(H+1),r);
   // Terminal-only membership oracle: no observations until H actions, and mismatch is absorbing.
   // Activation oracle: a random permutation of a one-hot progress state (failure goes to state zero).
   // At each length evaluate candidate bit 0 by replay, compare activation to reset state.
   // If bit zero fails and key is binary, infer bit 1; no semantic label for other progress states.
   let prefix=[],steps=0,words=H+1,episodes=0;
   const initial=perm[0];
   function query(w){let progress=0,dead=false;for(const b of w){steps++;if(!dead&&b===key[progress])progress++;else{dead=true;progress=0}}episodes++;words+=H+1;return perm[progress]}
   for(let k=0;k<H;k++){const a=query([...prefix,0]);prefix.push(+(a===initial))}
   if(prefix.some((b,j)=>b!==key[j]))throw Error("prefix recovery failed");
   // one final verification, terminal output available to all
   steps+=H;episodes++;
   // Binary-string threshold circuit: margin exposed vs clipped output.
   // Score query at all-zero input, then single-bit flips reveals each sign.
   const score=x=>x.reduce((z,b,j)=>z+ +(b===key[j]),0)-H;
   const zero=range(H).map(()=>0),base=score(zero),guess=range(H).map(j=>+(score(zero.map((_,k)=>+(k===j)))>base));
   if(guess.some((b,j)=>b!==key[j]))throw Error("score recovery failed");
   trials.push({activationSteps:steps,activationWords:words,activationEpisodes:episodes,weightWords:H,scoreQueries:H+2,scoreOps:H*(H+2)});
  }
  rows.push({H,trials:trials.length,mean:Object.fromEntries(Object.keys(trials[0]).map(k=>[k,mean(trials.map(t=>t[k]))])),exactTerminalMeanSteps:H*(2**H+1)/2,budgets:[128,512,2048,8192].map(B=>({B,terminalProbability:Math.min(1,Math.floor(B/H)/2**H),activationSuccess:mean(trials.map(t=>+(t.activationSteps<=B))),activationPlusWordsSuccess:mean(trials.map(t=>+(t.activationSteps+t.activationWords<=B)))}))});
 }
 return {rows,notes:"Toy positive controls, 256 seeded keys per horizon for access-oracle correctness checks; terminal-only results are exact uniform-prior calculations, not empirical key frequencies. Terminal-only fixed-length queries, no partial score or equivalence oracle. Activation oracle receives one-hot hidden progress (randomly permuted); replay cost counted. Weight words count only explicit key representation, not a neural checkpoint. Score queries use additive margin on separate threshold circuit; no neural model trained."};
}
console.log(JSON.stringify(costPilot(), null, 2));
