"""Offline acquisition assay for atlas.codec.extract NPZ banks (NumPy only).

Fit new node readouts; never fit on query graphs. This measures frozen-feature
reuse, not independent executor reconstruction or cross-algorithm fine-tuning.
"""
import argparse
import json
from pathlib import Path
import numpy as np

TARGETS = ('hops', 'wdist', 'lognsp', 'reach')
RIDGES = (.001, .01, .1, 1., 10.)


def predecessor_features(A, adj, source, mask, pi):
    """Trace native predicted pointers, not a shortest-path solver."""
    B, N = pi.shape
    out = np.zeros((B, N, 5), np.float32)
    for b in range(B):
        s = int(np.argmax(source[b]))
        for v in range(N):
            if not mask[b, v]:
                continue
            u, distance, seen = v, 0., set()
            while u != s and u not in seen:
                seen.add(u)
                p = int(pi[b, u])
                if not 0 <= p < N or not mask[b, p] or adj[b, p, u] <= 0:
                    break
                distance += A[b, p, u] if A[b, p, u] > 0 else 1.
                u = p
            valid = u == s
            out[b, v] = [valid, len(seen) if valid else -1.,
                         distance if valid else -1., len(seen), float(v == s)]
    return out


def graph_features(A, adj, s, m):
    edges = (adj > 0) & m[:, :, None] & m[:, None, :]
    edges &= ~np.eye(A.shape[-1], dtype=bool)[None]
    w = np.where(edges, A, 0.)
    ix = np.argmax(s, axis=1)
    b = np.arange(len(s))
    return np.stack([s, edges.sum(1), edges.sum(2), w.sum(1), w.sum(2),
                     edges[b, ix], edges[b, :, ix], w[b, ix], w[b, :, ix]], -1).astype(np.float32)


def sanitize(x):
    # Masked pointer logits can overflow when the extractor casts to float16.
    return np.nan_to_num(x.astype(np.float32), nan=0., posinf=100., neginf=-100.).clip(-100., 100.)


def logit_features(z):
    # [graphs, matrices, node, pointer]; sorted values avoid using node ID as a feature.
    z = sanitize(z)
    return np.concatenate([np.sort(z, axis=-1).transpose(0, 2, 1, 3),
                           np.sort(z, axis=-2).transpose(0, 3, 1, 2)], -1).reshape(z.shape[0], z.shape[2], -1)


def load_base(f, split):
    get = lambda key: f[f'{split}/{key}']
    A, adj, s, m = (get(k) for k in ('A', 'adj', 's1', 'm'))
    m = m > 0
    pi = get('decisions')[:, -1]
    targets = np.stack([get('target_' + t) for t in TARGETS], -1).astype(np.float64)
    return graph_features(A, adj, s, m), predecessor_features(A, adj, s, m, pi), m, targets


def feature_bank(f, split, mode, k, seed):
    get = lambda key: f[f'{split}/{key}']
    if mode == 'input' or mode == 'predecessor':
        return None
    if mode == 'hidden':
        z = sanitize(get('nodes'))
        return z.transpose(0, 4, 1, 2, 3).reshape(z.shape[0], z.shape[-1], -1)
    natural = get('logits')
    final = natural[:, -1:]
    if mode == 'final':
        return logit_features(final)
    # Every arm below gets final plus k-1 additional matrices; selection is
    # deterministic and nested within a teacher, and never uses target labels.
    if mode == 'early':
        pool = natural[:, :-1]
    elif mode == 'fd':
        a = get('fd'); pool = a.reshape(a.shape[0], -1, *a.shape[-2:])
    elif mode == 'continuation':
        pool = get('cont')
    else:
        raise ValueError(mode)
    if k - 1 > pool.shape[1]:
        raise ValueError(f'{mode}: insufficient matrices for k={k}')
    ix = np.random.default_rng(seed).permutation(pool.shape[1])[:k-1]
    return logit_features(np.concatenate([final, pool[:, ix]], 1))


def compress(x, width, seed):
    if x is None or width == 0 or x.shape[-1] <= width:
        return x
    # Same projection for support/query; fixed per seed, no fitted query statistics.
    rng = np.random.default_rng(seed)
    P = rng.standard_normal((x.shape[-1], width), dtype=np.float32) / np.sqrt(width)
    return x @ P


def design(parts, train_mask, test_parts):
    """Center/scale blocks on fitting nodes only; isotropic block scaling."""
    a, b = [], []
    for x, q in zip(parts, test_parts):
        u = x[train_mask].astype(np.float64)
        mu = u.mean(0)
        scale = max(np.sqrt(np.mean((u - mu)**2)) * np.sqrt(u.shape[1]), 1e-8)
        a.append((u - mu) / scale)
        b.append((q.astype(np.float64) - mu) / scale)
    return np.column_stack(a), np.concatenate(b, axis=-1)


def predict_ridge(x, y, q, l):
    mu = y.mean(0)
    c = np.linalg.solve(x.T @ x + l*np.eye(x.shape[1]), x.T @ (y-mu))
    return q @ c + mu


def fit_predict(parts, mask, y, query_parts, graph_ids):
    # Each graph is entirely in one fold. All preprocessing is refitted per fold.
    n = len(graph_ids)
    if n < 2:
        raise ValueError('need at least two support graphs')
    loss = np.zeros((len(RIDGES), len(TARGETS)))
    for held in np.array_split(graph_ids, min(3, n)):
        train = np.setdiff1d(graph_ids, held)
        tm = mask[train]
        x, q = design([p[train] for p in parts], tm, [p[held] for p in parts])
        yy = y[train][tm]
        vm = mask[held]
        for i, l in enumerate(RIDGES):
            diff = predict_ridge(x, yy, q[vm], l) - y[held][vm]
            loss[i] += (diff**2).sum(0)
    best = loss.argmin(0)
    tm = mask[graph_ids]
    x, q = design([p[graph_ids] for p in parts], tm, query_parts)
    yy = y[graph_ids][tm]
    pred = np.empty((*q.shape[:-1], len(TARGETS)))
    for i in np.unique(best):
        use = best == i
        pred[..., use] = predict_ridge(x, yy[:, use], q, RIDGES[i])
    return pred, [RIDGES[i] for i in best]


def metrics(pred, y, mask):
    rows = {}
    for i, t in enumerate(TARGETS):
        p, v = pred[..., i][mask], y[..., i][mask]
        den = float(np.sum(v*v))
        r = {'nmse': float(np.sum((p-v)**2)/den) if den > 0 else None,
             'mae': float(np.mean(np.abs(p-v))), 'nodes': len(v)}
        if t in ('hops', 'wdist'):
            keep = v >= 0
            r['reachable_mae'] = float(np.mean(np.abs(p[keep]-v[keep]))) if keep.any() else None
        if t == 'reach':
            r['accuracy'] = float(np.mean((p >= .5) == (v >= .5)))
            r['balanced_accuracy'] = (float((np.mean(p[v >= .5] >= .5) + np.mean(p[v < .5] < .5))/2)
                                      if np.any(v >= .5) and np.any(v < .5) else None)
        rows[t] = r
    return rows


def evaluate(path, budgets, widths, matrix_counts, seeds):
    with np.load(path, allow_pickle=False) as f:
        meta = json.loads(str(f['meta'].item()))
        sx, sp, sm, sy = load_base(f, 'support')
        qx, qp, qm, qy = load_base(f, 'query')
        if max(budgets) > len(sx):
            raise ValueError('budget exceeds support graph count')
        results = []
        for seed in seeds:
            order = np.random.default_rng(seed).permutation(len(sx))
            for mode in ('input', 'predecessor', 'final', 'early', 'fd', 'continuation', 'hidden'):
                ks = matrix_counts if mode in ('early', 'fd', 'continuation') else [1 if mode == 'final' else 0]
                for k in ks:
                    a = feature_bank(f, 'support', mode, k, seed)
                    b = feature_bank(f, 'query', mode, k, seed)
                    ws = widths if a is not None else [0]
                    for width in ws:
                        aa, bb = compress(a, width, seed), compress(b, width, seed)
                        base_s, base_q = [sx], [qx]
                        if mode != 'input':
                            base_s.append(sp); base_q.append(qp)
                        controls = [False, True] if mode == 'hidden' else [False]
                        for shuffled in controls:
                            ss, qq = list(base_s), list(base_q)
                            if aa is not None:
                                if shuffled:
                                    rng = np.random.default_rng(seed + 912)
                                    # Wrong-graph feature control; keep labels/input/pointers intact.
                                    ss.append(aa[rng.permutation(len(aa))]); qq.append(bb[rng.permutation(len(bb))])
                                else:
                                    ss.append(aa); qq.append(bb)
                            for n in budgets:
                                pred, reg = fit_predict(ss, sm, sy, qq, order[:n])
                                results.append(dict(net=meta['net'], qualification=meta.get('qualified_16'),
                                                    seed=seed, graphs=n, labeled_nodes=int(sm[order[:n]].sum()),
                                                    mode=mode, matrices=k, width=width, shuffled=shuffled,
                                                    raw_feature_width=0 if a is None else a.shape[-1],
                                                    retained_feature_width=0 if aa is None else aa.shape[-1],
                                                    ridge=reg, metrics=metrics(pred, qy, qm)))
        return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('banks', nargs='+', type=Path)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--budgets', nargs='+', type=int, default=[4, 16, 64])
    p.add_argument('--widths', nargs='+', type=int, default=[64])
    p.add_argument('--matrices', nargs='+', type=int, default=[2, 4])
    p.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    a = p.parse_args()
    if min(a.budgets) < 2 or min(a.widths) < 0 or not all(2 <= k <= 8 for k in a.matrices):
        p.error('budgets >=2, widths >=0 (0 = full), matrices 2..8')
    a.out.parent.mkdir(parents=True, exist_ok=True)
    # Write each completed teacher atomically to preserve partial progress.
    if a.out.exists():
        p.error('output exists; choose a new path')
    rows = []
    for bank in a.banks:
        rows.extend(evaluate(bank, a.budgets, a.widths, a.matrices, a.seeds))
        tmp = a.out.with_suffix('.tmp')
        tmp.write_text(json.dumps({'protocol': vars(a) | {'banks': [str(v) for v in a.banks], 'out': str(a.out)},
                                   'rows': rows}, indent=2, allow_nan=False))
        tmp.replace(a.out)
        print(f'{bank}: {len(rows)} rows total', flush=True)


if __name__ == '__main__':
    main()
