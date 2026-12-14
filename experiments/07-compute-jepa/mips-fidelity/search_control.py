"""Stronger behavior-only control: multistart state merging, choose smallest consistent machine.
No reference algorithm or query labels used in selection.
"""
import json,random,time
import torch as t
from teachers import Teacher,ROOT
from extract import random_panel,rpni,evaluation
from verify import verify,reference

def search(o,seed,restarts=16):
    rg=random.Random(seed);keys=list(o.cache);best=None;cost=0
    for j in range(restarts):
        if j:rg.shuffle(keys)
        m=rpni({p:o.cache[p] for p in keys})
        assert all(tuple(m.run([p])[0][0])==o.cache[p] for p in keys)
        if best is None or len(m.trans)<len(best.trans):best=m
    return best

def main():
    t.set_num_threads(1);rows=[]
    for rec in json.loads((ROOT/'teachers.json').read_text()):
        task,seed=rec['task'],rec['seed'];m=Teacher();m.load_state_dict(t.load(ROOT/f'{task}-{seed}.pt',weights_only=True));m.eval()
        for panel in (903,904):
            for budget in (2,4,8,16):
                start=time.perf_counter();o=random_panel(m,budget,panel);mod=search(o,seed);rows.append(dict(task=task,seed=seed,panel_seed=panel,budget=budget,arm='multistart_behavior',queries=len(o.cache),teacher_steps=o.steps,seconds=time.perf_counter()-start,**evaluation(mod,m,task,1042),certificate=verify(mod,reference(task))));(ROOT/'search_control.json').write_text(json.dumps(rows,indent=2))
        print(task,seed,flush=True)
if __name__=='__main__':main()
