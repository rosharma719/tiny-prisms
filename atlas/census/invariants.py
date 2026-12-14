"""Cross-layer invariants of the census block under its verified symmetries (see symmetry.py).

Unlike per-tensor spectra, these follow connectivity across layers. Every path from the residual stream back
to it is a matrix X with X -> R^T X R under a residual permutation R and unchanged under test-channel and
MLP-unit permutations: the gate g, the four test paths (a or b, through count or witness channels, then o),
and the MLP's linear path f1 f2. Their singular values, traces and pairwise traces tr(X^T Y) are therefore
exact invariants. Per-unit properties (a witness channel's threshold and its in and out weights, a count
pair's two legs, an MLP unit's in and out norms) enter as set statistics, which are permutation invariant.
"""

import numpy as np

QUANTILES = np.linspace(0, 1, 7)


def jax_layout(state):
    """Torch-style census block tensors back in the JAX (in, out) layout, as float64 numpy."""
    get = lambda k: state[k].numpy().astype(np.float64)  # noqa: E731
    w = {k: get(f"block.{k}.weight").T for k in ("a", "b", "g", "o", "f1", "f2")}
    w |= {f"b{k}": get(f"block.{k}.bias") for k in ("a", "b", "g", "o", "f1", "f2")}
    w["th"] = get("block.th_t.weight")
    return w


def unit_stats(rows):
    rows = np.asarray(rows)
    return np.concatenate([np.quantile(rows, QUANTILES, axis=0).ravel(), rows.mean(0), rows.std(0)])


def cosine(x, y):
    return (x * y).sum(0) / (np.linalg.norm(x, axis=0) * np.linalg.norm(y, axis=0) + 1e-12)


def invariants(state):
    w = jax_layout(state)
    h = w["th"].shape[0]
    c, s = slice(0, h), slice(h, None)
    paths = {
        "g": w["g"],
        "a_count": w["a"][:, c] @ w["o"][c],
        "b_count": w["b"][:, c] @ w["o"][c],
        "a_witness": w["a"][:, s] @ w["o"][s],
        "b_witness": w["b"][:, s] @ w["o"][s],
        "mlp": w["f1"] @ w["f2"],
    }
    parts = []
    names = sorted(paths)
    for k in names:
        x = paths[k]
        sv = np.linalg.svd(x, compute_uv=False)
        parts += [np.linalg.norm(x), np.trace(x), *(sv[:16] / (sv.sum() + 1e-12))]
    for i, k in enumerate(names):
        for m in names[i + 1 :]:
            x, y = paths[k], paths[m]
            parts.append(np.trace(x.T @ y) / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12))
    a, b, o = w["a"], w["b"], w["o"]
    witness = np.stack([w["th"], np.linalg.norm(a[:, s], axis=0), np.linalg.norm(b[:, s], axis=0),
                        np.linalg.norm(o[s], axis=1), w["ba"][s], w["bb"][s], cosine(a[:, s], b[:, s])], 1)
    even, odd = np.arange(0, h, 2), np.arange(1, h, 2)
    count = np.stack([np.linalg.norm(a[:, even], axis=0), np.linalg.norm(a[:, odd], axis=0),
                      np.linalg.norm(b[:, even], axis=0), np.linalg.norm(b[:, odd], axis=0),
                      cosine(a[:, even], a[:, odd]), cosine(b[:, even], b[:, odd]),
                      w["ba"][even] - w["ba"][odd], w["bb"][even] - w["bb"][odd],
                      np.linalg.norm(o[even], axis=1), np.linalg.norm(o[odd], axis=1)], 1)
    mlp = np.stack([w["bf1"], np.linalg.norm(w["f1"], axis=0), np.linalg.norm(w["f2"], axis=1),
                    cosine(w["f1"], w["f2"].T)], 1)
    biases = [np.linalg.norm(w[k]) for k in ("bg", "bo", "bf2")]
    return np.concatenate([parts, unit_stats(witness), unit_stats(count), unit_stats(mlp), biases])
