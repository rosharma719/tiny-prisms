"""Git Re-Basin weight matching (Ainsworth et al. 2023) for the census processor's exact symmetries.

The census block's verified function-preserving permutations (atlas/census/symmetry.py) form four
groups: residual channels (128), MLP units (312), count pairs (32, pairs move together) and witness
channels (64, each with its own threshold). Weight matching chooses, for a network N and a reference
R, the permutation in each group that maximizes the inner product between R's block and N's permuted
block; groups are solved in turn as linear assignment problems with the others fixed, until no group
changes. The residual group includes g's two residual axes (the other axis held at the current
permutation, as in the paper's coordinate descent). The read-out heads are permuted along with the
block (symmetry.apply), so the aligned network computes exactly the same function; alignment()
verifies that on decisions before use.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment

from atlas.census.symmetry import apply


def _blk(p):
    return {k[4:]: np.asarray(v, np.float64) for k, v in p.items() if k.startswith("blk/")}


def match(ref_flat, net_flat, rounds=50, seed=0):
    """Permutations (mlp, pairs, witness, residual) aligning net to ref, and the objective trace."""
    R = _blk(ref_flat)
    D, M, h = R["a"].shape[0], R["f1"].shape[1], R["th_t"].shape[0]
    rng = np.random.default_rng(seed)
    perm = {"mlp": np.arange(M), "pairs": np.arange(h // 2), "witness": np.arange(D - h), "residual": np.arange(D)}
    trace = []

    def current():
        return _blk(apply(net_flat, **perm))

    def objective(N):
        return sum(float((R[k] * N[k]).sum()) for k in R)

    def lap(S):
        rows, cols = linear_sum_assignment(S, maximize=True)
        return cols[np.argsort(rows)]

    for _ in range(rounds):
        changed = False
        for group in rng.permutation(["mlp", "pairs", "witness", "residual"]):
            # Undo this group's permutation, build the similarity between ref units and net units.
            saved = perm[group]
            perm[group] = np.arange(len(saved))
            N = current()
            if group == "mlp":
                S = R["f1"].T @ N["f1"] + R["f2"] @ N["f2"].T + np.outer(R["bf1"], N["bf1"])
            elif group == "witness":
                sl = slice(h, D)
                S = (R["a"][:, sl].T @ N["a"][:, sl] + R["b"][:, sl].T @ N["b"][:, sl]
                     + np.outer(R["ba"][sl], N["ba"][sl]) + np.outer(R["bb"][sl], N["bb"][sl])
                     + np.outer(R["th_t"], N["th_t"]) + R["o"][sl] @ N["o"][sl].T)
            elif group == "pairs":
                S = 0
                for off in (0, 1):
                    sl = slice(off, h, 2)
                    S = S + (R["a"][:, sl].T @ N["a"][:, sl] + R["b"][:, sl].T @ N["b"][:, sl]
                             + np.outer(R["ba"][sl], N["ba"][sl]) + np.outer(R["bb"][sl], N["bb"][sl])
                             + R["o"][sl] @ N["o"][sl].T)
            else:
                # g's column axis held at the saved residual permutation (coordinate descent).
                g_cols = N["g"][:, saved]
                S = (R["a"] @ N["a"].T + R["b"] @ N["b"].T + R["f1"] @ N["f1"].T
                     + R["o"].T @ N["o"] + R["f2"].T @ N["f2"] + R["g"] @ g_cols.T + R["g"].T @ N["g"][saved]
                     + np.outer(R["bg"], N["bg"]) + np.outer(R["bo"], N["bo"]) + np.outer(R["bf2"], N["bf2"]))
            new = lap(S)
            changed |= not np.array_equal(new, saved)
            perm[group] = new
        trace.append(objective(current()))
        if not changed:
            break
    return perm, trace


def distance(ref_flat, net_flat):
    R, N = _blk(ref_flat), _blk(net_flat)
    return float(np.sqrt(sum(((R[k] - N[k]) ** 2).sum() for k in R)) / np.sqrt(sum((R[k] ** 2).sum() for k in R)))


def align(ref_flat, net_flat):
    """The aligned copy of net (block and heads), its permutations, and relative distances to ref."""
    perm, trace = match(ref_flat, net_flat)
    aligned = apply(net_flat, **perm)
    return aligned, perm, {"before": distance(ref_flat, net_flat), "after": distance(ref_flat, aligned),
                           "rounds": len(trace)}
