"""Replication at low evidence budgets with independently seeded support panels."""
import json,time,argparse
import torch as t
from teachers import Teacher,ROOT
from extract import random_panel,rpni,evaluation
from future import future

def main():
    p=argparse.ArgumentParser();p.add_argument('--panel-seeds',type=int,nargs='+',default=[903,904]);p.add_argument('--budgets',type=int,nargs='+',default=[2,4,8,16]);a=p.parse_args();t.set_num_threads(1);rows=[]
    for rec in json.loads((ROOT/'teachers.json').read_text()):
        task,seed=rec['task'],rec['seed']
        if rec['qual20']['exact']<.98 or rec['qual50']['exact']<.95:continue
        m=Teacher();m.load_state_dict(t.load(ROOT/f'{task}-{seed}.pt',weights_only=True));m.eval()
        for panel in a.panel_seeds:
            for budget in a.budgets:
                o=random_panel(m,budget,panel);start=time.perf_counter();b=rpni(o.cache);f,meta=future(o,seed)
                for arm,mod in [('passive_behavior',b),('future_hidden',f)]:
                    rows.append(dict(task=task,seed=seed,panel_seed=panel,budget=budget,arm=arm,queries=len(o.cache),teacher_steps=o.steps,**evaluation(mod,m,task,1042)))
                (ROOT/'low_budget.json').write_text(json.dumps(rows,indent=2));print(task,seed,panel,budget,[(r['arm'],round(r['lengths']['50']['gold_exact'],3)) for r in rows[-2:]],round(time.perf_counter()-start,2),flush=True)
if __name__=='__main__':main()
