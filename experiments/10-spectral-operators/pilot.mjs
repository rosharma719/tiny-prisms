// Exact finite-state spectral/JEPA diagnostic. Run: node pilot.mjs > results.json
function runPilot() {
  const N=64,D=63, actions=["flip0","flip1","flip2","rotate","swap01","toffoli"];
  const range=n=>Array.from({length:n},(_,i)=>i);
  const zero=(n,m)=>range(n).map(()=>Array(m).fill(0));
  const tr=A=>A[0].map((_,j)=>A.map(r=>r[j]));
  const mm=(A,B)=>{const C=zero(A.length,B[0].length);for(let i=0;i<A.length;i++)for(let k=0;k<B.length;k++){const a=A[i][k];if(a!==0)for(let j=0;j<B[0].length;j++)C[i][j]+=a*B[k][j]}return C};
  const mean=A=>A.reduce((a,b)=>a+b,0)/A.length;
  const sumMat=As=>{const A=zero(As[0].length,As[0][0].length);for(const B of As)for(let i=0;i<A.length;i++)for(let j=0;j<A[0].length;j++)A[i][j]+=B[i][j]/As.length;return A};
  const eye=n=>range(n).map(i=>range(n).map(j=>+(i===j)));
  function rng(seed){return ()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return (seed+.5)/4294967296}}
  function f(s,a){const b=s&7;let y;if(a<3)y=b^(1<<a);else if(a===3)y=((b<<1)|(b>>2))&7;else if(a===4)y=(b&4)|((b&1)<<1)|((b&2)>>1);else y=b^(((b&3)===3)?4:0);return (s&56)|y}
  const walsh=(s,m)=>{let x=s&m,p=0;while(x){p^=1;x&=x-1}return p?-1:1};
  const W=range(N).map(s=>range(D).map(i=>walsh(s,i+1)));
  const ops=actions.map((_,a)=>{const B=zero(D,D);for(let s=0;s<N;s++)for(let i=0;i<D;i++)for(let j=0;j<D;j++)B[i][j]+=W[s][i]*W[f(s,a)][j]/N;return B});
  // Uniform full-state marginal; independent nuisance reset kills target Walsh modes involving nuisance.
  const resetOps=ops.map(A=>A.map(r=>r.map((v,j)=>j<7?v:0)));
  function eigh(A){
    A=A.map(r=>r.slice());const V=eye(A.length),n=A.length;
    for(let sweep=0;sweep<100;sweep++){let max=0;for(let p=0;p<n;p++)for(let q=p+1;q<n;q++){const b=A[p][q];max=Math.max(max,Math.abs(b));if(Math.abs(b)<1e-12)continue;
      const a=A[p][p],d=A[q][q],theta=.5*Math.atan2(2*b,d-a),c=Math.cos(theta),s=Math.sin(theta);
      for(let k=0;k<n;k++)if(k!==p&&k!==q){const x=A[k][p],y=A[k][q];A[k][p]=A[p][k]=c*x-s*y;A[k][q]=A[q][k]=s*x+c*y}
      A[p][p]=c*c*a-2*s*c*b+s*s*d;A[q][q]=s*s*a+2*s*c*b+c*c*d;A[p][q]=A[q][p]=0;
      for(let k=0;k<n;k++){const x=V[k][p],y=V[k][q];V[k][p]=c*x-s*y;V[k][q]=s*x+c*y}
    }if(max<1e-10)break}
    const idx=range(n).sort((i,j)=>A[j][j]-A[i][i]);return {vals:idx.map(i=>A[i][i]),V:V.map(r=>idx.map(i=>r[i]))}
  }
  function rotateTies(V,vals,seed){
    const R=rng(seed),B=V.map(r=>r.slice());let i=0;
    while(i<vals.length){let j=i+1;while(j<vals.length&&Math.abs(vals[j]-vals[i])<1e-8)j++;
      // Haar basis within each degenerate eigenspace via Gaussian QR.
      const cols=[];for(let k=i;k<j;k++){let v=range(j-i).map(()=>Math.sqrt(-2*Math.log(R()))*Math.cos(2*Math.PI*R()));for(let pass=0;pass<2;pass++)for(const u of cols){const dot=v.reduce((z,x,t)=>z+x*u[t],0);v=v.map((x,t)=>x-dot*u[t])}const norm=Math.hypot(...v);cols.push(v.map(x=>x/norm))}
      for(let k=i;k<j;k++)for(let r=0;r<D;r++)B[r][k]=cols[k-i].reduce((z,x,t)=>z+x*V[r][i+t],0);i=j
    }return B
  }
  const seqR=rng(48201),seqs={1:range(6).map(a=>[a]),2:range(36).map(i=>[i%6,Math.floor(i/6)]),4:range(64).map(()=>range(4).map(()=>Math.floor(seqR()*6))),8:range(64).map(()=>range(8).map(()=>Math.floor(seqR()*6)))};
  function evaluate(V,k,As){
    const B=V.map(r=>r.slice(0,k)),Bt=tr(B),E=mm(W,B),Ms=As.map(A=>mm(mm(Bt,A),B)), dec=tr([B[0],B[1],B[3]]);
    let closure=0,den=0;for(let a=0;a<As.length;a++){const AB=mm(As[a],B),back=mm(B,Ms[a]);for(let i=0;i<D;i++)for(let j=0;j<k;j++){closure+=(AB[i][j]-back[i][j])**2;den+=AB[i][j]**2}}
    const out={closure:den>1e-12?Math.sqrt(closure/den):0,semantic_overlap:[0,1,3].reduce((z,i)=>z+B[i].reduce((s,v)=>s+v*v,0),0)/3};
    for(const [len,ss] of Object.entries(seqs)){let exact=0,bits=0,n=0;for(const seq of ss){let C=dec;for(let t=seq.length-1;t>=0;t--)C=mm(Ms[seq[t]],C);const pred=mm(E,C);for(let s=0;s<N;s++){let y=s;for(const a of seq)y=f(y,a);let ok=true;for(let b=0;b<3;b++){const hit=(pred[s][b]<-1e-9)===Boolean(y&(1<<b));bits+=+hit;ok&&=hit}exact+=+ok;n++}}out["exact"+len]=exact/n;out["bits"+len]=bits/(3*n)}
    return out
  }
  const panels=[];
  for(const [view,As] of [["persistent",ops],["reset",resetOps]]){
    const passive=sumMat(As), Gp=mm(tr(passive),passive),Gc=sumMat(As.map(A=>mm(tr(A),A)));
    for(const [objective,G] of [["passive",Gp],["controlled",Gc],["random",eye(D)]]){
      const eig=eigh(G),trace=eig.vals.reduce((x,y)=>x+y,0);
      // Numerical eigensolver audit.
      let err=0;const GV=mm(G,eig.V);for(let i=0;i<D;i++)for(let j=0;j<D;j++)err=Math.max(err,Math.abs(GV[i][j]-eig.V[i][j]*eig.vals[j]));if(err>1e-8)throw Error("eigen residual "+err);
      const ranks=[1,3,7,15,31,63],runs=8, rows=ranks.map(k=>({k,energy:eig.vals.slice(0,k).reduce((x,y)=>x+y,0)/trace,metrics:[]}));
      for(let seed=1;seed<=runs;seed++){const V=rotateTies(eig.V,eig.vals,seed+800);for(const row of rows)row.metrics.push(evaluate(V,row.k,As))}
      panels.push({view,objective,eigen_residual:err,spectrum:eig.vals,rows:rows.map(({k,energy,metrics})=>({k,energy,mean:Object.fromEntries(Object.keys(metrics[0]).map(key=>[key,mean(metrics.map(r=>r[key]))])),min_exact8:Math.min(...metrics.map(x=>x.exact8)),max_exact8:Math.max(...metrics.map(x=>x.exact8))}))});
    }
  }
  for(const p of panels){const full=p.rows.at(-1);if(full.mean.exact8!==1||full.mean.exact1!==1)throw Error("full rank failed")}
  return {states:N,centered_dimension:D,actions,sequence_counts:Object.fromEntries(Object.entries(seqs).map(([k,v])=>[k,v.length])),tie_seeds:8,panels};
}
console.log(JSON.stringify(runPilot(), null, 2));
