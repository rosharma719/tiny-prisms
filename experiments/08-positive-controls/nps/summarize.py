"""Summarize NPS arithmetic runs: rule/operation segregation and MSE by sequence length.

Upstream eval reports MSE summed over the sequence's steps (averaged over batches);
we report that number (to compare with the upstream README) and the per-step mean.
Usage: python summarize.py <runs dir> <out json>
"""
import ast, glob, json, os, re, statistics as st, sys

runs, out = sys.argv[1], sys.argv[2]
res = {}
for d in sorted(glob.glob(os.path.join(runs, '*-*-*-*-False'))):
    name = os.path.basename(d)
    nr, _, nhid, seed, _ = name.split('-')
    log = open(os.path.join(d, 'train.log')).read()
    best = re.findall(r'best_eval_mse:tensor\(([0-9.e-]+)', log)
    lengths = {}
    for t in [10, 20, 30, 40, 50]:
        f = os.path.join(d, f'{t}.txt')
        if os.path.exists(f):
            v = float(re.search(r'([0-9.e-]+)', open(f).read().replace('tensor', '')).group(1))
            lengths[t] = dict(summed=v, per_step=v / t)
    purity = None
    if nr != '0':
        # One eval block per log interval: 'eval_mse:X' then 'eval stats' with rule usage.
        parts = log.split('eval stats')
        evals = []
        for before, after in zip(parts[:-1], parts[1:]):
            mse = float(re.findall(r'eval_mse:tensor\(([0-9.e-]+)', before)[-1])
            usage = {int(k): ast.literal_eval(v) for k, v in re.findall(r'^(\d+) : (\{.*?\})', after.split('best_eval_mse')[0], re.M)}
            tot = sum(sum(u.values()) for u in usage.values())
            pur = sum(max(u.values()) for u in usage.values()) / tot
            won = len({max(u, key=u.get) for u in usage.values() if sum(u.values()) > 0.05 * tot})
            evals.append(dict(mse=mse, purity=pur, ops_with_own_rule=won, usage=usage))
        ib = min(range(len(evals)), key=lambda i: evals[i]['mse'])
        first_seg = next((i for i, e in enumerate(evals) if e['purity'] > 0.99 and e['ops_with_own_rule'] == 3), None)
        res_rules = dict(n_evals=len(evals), best_eval_index=ib, at_best=evals[ib], final=evals[-1],
                         first_full_segregation_eval=first_seg,
                         purity_trace=[round(e['purity'], 3) for e in evals])
        purity = evals[ib]['purity']
    else:
        res_rules = None
    res[name] = dict(model='NPS' if nr != '0' else f'baseline_nhid{nhid}', seed=int(seed),
                     best_eval_mse_summed=float(best[-1]) if best else None, lengths=lengths, rules=res_rules)
agg = {}
for name, r in res.items():
    agg.setdefault(r['model'], []).append(r)
table = {}
for m, rs in agg.items():
    row = {'n_seeds': len(rs)}
    for t in [10, 20, 30, 40, 50]:
        vals = [r['lengths'][t]['summed'] for r in rs if t in r['lengths']]
        if vals:
            row[f'len{t}'] = dict(mean=st.mean(vals), min=min(vals), max=max(vals))
    if m == 'NPS':
        row['purity_at_best_ckpt'] = [round(r['rules']['at_best']['purity'], 3) for r in rs]
        row['purity_final'] = [round(r['rules']['final']['purity'], 3) for r in rs]
        row['first_full_segregation_eval_of'] = [(r['rules']['first_full_segregation_eval'], r['rules']['n_evals']) for r in rs]
    table[m] = row
json.dump(dict(runs=res, summary=table), open(out, 'w'), indent=1)
for m, row in table.items():
    print(m, row['n_seeds'], ' '.join(f"L{t}={row[f'len{t}']['mean']:.4f}[{row[f'len{t}']['min']:.4f},{row[f'len{t}']['max']:.4f}]" for t in [10, 20, 30, 40, 50] if f'len{t}' in row), row.get('purity_at_best_ckpt'), row.get('purity_final'), row.get('first_full_segregation_eval_of'))
