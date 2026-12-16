import torch as t, time,json
from pathlib import Path
import base as b
ROOT=Path(__file__).parent
# Train from final answers of composed programs only; no loss on intermediate states.
def main():
 rows=[]
 for seed in [11,22,33]:
  t.manual_seed(seed);g=t.Generator().manual_seed(seed+911);m=b.Executor('shared');o=t.optim.AdamW(m.parameters(),lr=.003);start=time.perf_counter()
  for s in range(1,2401):
   x,p,ys=b.batch(b.train,64,6,g);l=m(x,p);loss=b.ce(l[-1],ys[-1]);o.zero_grad();loss.backward();t.nn.utils.clip_grad_norm_(m.parameters(),1);o.step()
   if s in [600,1200,1800,2400]:
    r={'seed':seed,'step':s,'seen':b.ev(m,b.train,6,900),'held':b.ev(m,b.held,6,901),'depth4':b.ev(m,b.all4,6,903),'size12':b.ev(m,b.held,12,904)};print(r,flush=True);rows.append(r)
    if r['seen']['exact']>=.99 and r['seen']['steps'][0]>=.99 and r['held']['exact']>=.99:break
  t.save(m.state_dict(),ROOT/f'teacher{seed}.pt');print('seconds',seed,time.perf_counter()-start,flush=True);(ROOT/'teachers.json').write_text(json.dumps(rows,indent=2))
if __name__=='__main__':main()
