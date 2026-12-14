"""Aggregate few-shot results: MemoryAnti accuracy (strict criterion) per trial budget,
mean and spread over seeds, plus accuracy on the three pretraining tasks.
Usage: python summarize.py <out dir> <summary json>
"""
import glob, json, os, sys
import numpy as np

out, dst = sys.argv[1], sys.argv[2]
ORDER = ['contextrnn', 'hyper', 'owp', 'adam_ft', 'adam_scratch']
runs = {}
for f in glob.glob(os.path.join(out, 'fewshot', '*.json')):
    r = json.load(open(f))
    runs.setdefault(r['method'], {})[r['seed']] = r
summary = {}
for m in ORDER:
    if m not in runs:
        continue
    seeds = sorted(runs[m])
    budgets = runs[m][seeds[0]]['budgets']
    new = np.array([[row['perf'][-1] for row in runs[m][s]['rows']] for s in seeds])
    old = np.array([[np.mean(row['perf'][:-1]) for row in runs[m][s]['rows']] for s in seeds])
    summary[m] = dict(seeds=seeds, budgets=budgets,
                      new_mean=new.mean(0).tolist(), new_min=new.min(0).tolist(), new_max=new.max(0).tolist(),
                      new_per_seed=new.tolist(), old_mean=old.mean(0).tolist(), old_per_seed=old.tolist())
json.dump(summary, open(dst, 'w'), indent=1)
show = [0, 8, 20, 40, 128, 512]
print('MemoryAnti accuracy, mean [min-max] over seeds')
print('method'.ljust(13) + ''.join(f'{b:>18}' for b in show))
for m, s in summary.items():
    cells = []
    for b in show:
        i = s['budgets'].index(b)
        cells.append(f"{s['new_mean'][i]:.2f} [{s['new_min'][i]:.2f}-{s['new_max'][i]:.2f}]")
    print(m.ljust(13) + ''.join(f'{c:>18}' for c in cells), f"n={len(s['seeds'])}")
print('\nMean accuracy on the three pretraining tasks')
for m, s in summary.items():
    print(m.ljust(13) + ''.join(f"{s['old_mean'][s['budgets'].index(b)]:>18.2f}" for b in show))
