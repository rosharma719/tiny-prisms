"""Check the released linear-attention implementation against one regression GD step."""

import json
import sys
from pathlib import Path

import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path("runs/glass")
SOURCE = ROOT / "upstream/self-organising-systems/transformers_learn_icl_by_gd"
MESA = ROOT / "upstream/mesa-optimization"
SEED = 601201


def mesa_parity(rng):
    sys.path.insert(0, str(MESA.resolve()))
    from src.mesa import mesa_layer, mesa_layer_custom_bwd

    x, query = (rng.normal(size=(128, 16, 4)).astype("float32") for _ in range(2))
    y = rng.normal(size=(128, 16, 1)).astype("float32")
    penalty = 0.25
    reference = np.empty_like(y)
    for t in range(x.shape[1]):
        design = x[:, : t + 1].astype("float64")
        xt = design.transpose(0, 2, 1)
        w = np.linalg.solve(xt @ design + penalty * np.eye(4), xt @ y[:, : t + 1])
        reference[:, t] = (query[:, t : t + 1] @ w)[:, 0]
    plain = np.array(mesa_layer(x, y, query, 1 / penalty, False))
    custom = np.array(mesa_layer_custom_bwd(x, y, query, 1 / penalty, False))
    np.testing.assert_allclose(plain, reference, atol=3e-4, rtol=3e-4)
    np.testing.assert_allclose(custom, plain, atol=3e-5, rtol=3e-5)
    return {
        "sequences": len(x),
        "positions": x.shape[1],
        "max_abs_ridge_error": float(np.max(np.abs(plain - reference))),
        "max_abs_custom_error": float(np.max(np.abs(custom - plain))),
    }


def main():
    sys.path.insert(0, str(SOURCE.resolve()))
    from src.attn import MultiHeadAttention

    def compute(q, k, residual, *, identity):
        def eye(shape, dtype):
            return jnp.eye(*shape, dtype=dtype)

        attention = MultiHeadAttention(
            1,
            4,
            w_init=eye if identity else hk.initializers.RandomNormal(0.15),
            value_size=1,
            model_size=1,
            use_softmax=False,
        )
        return attention(q, k, residual)[0][..., 0, 0]

    def data(rng, n):
        support = rng.normal(size=(n, 8, 4)).astype("float32")
        query = rng.normal(size=(n, 1, 4)).astype("float32")
        weights = rng.normal(size=(n, 4, 1)).astype("float32")
        return query, support, support @ weights, (query @ weights)[:, 0, 0]

    rng = np.random.default_rng(SEED)
    q, x, y, truth = data(rng, 256)
    key = jax.random.PRNGKey(SEED)
    identity = hk.without_apply_rng(
        hk.transform(lambda q, x, y: compute(q, x, y, identity=True))
    )
    params = identity.init(key, q, x, y)
    baseline = np.array(identity.apply(params, q, x, y))
    gd = (q @ (np.swapaxes(x, -1, -2) @ y))[:, 0, 0]
    np.testing.assert_allclose(baseline, gd, atol=3e-5, rtol=3e-6)
    learned = hk.without_apply_rng(
        hk.transform(lambda q, x, y: compute(q, x, y, identity=False))
    )
    state = learned.init(key, q, x, y)

    def loss(p, query, support, labels, gold):
        return jnp.mean((learned.apply(p, query, support, labels) - gold) ** 2)

    @jax.jit
    def step(p, data):
        gradients = jax.grad(loss)(p, *data)
        return jax.tree.map(lambda w, g: w - 0.005 * g, p, gradients)

    before = float(loss(state, q, x, y, truth))
    for _ in range(700):
        state = step(state, data(rng, 128))
    trained = np.array(learned.apply(state, q, x, y))
    scale = float(np.dot(gd, truth) / np.dot(gd, gd))
    report = {
        "samples": len(truth),
        "max_error_identity_vs_gd": float(np.max(np.abs(gd - baseline))),
        "untrained_mse": before,
        "trained_mse": float(np.mean((trained - truth) ** 2)),
        "best_scalar_gd_mse_on_this_panel": float(np.mean((scale * gd - truth) ** 2)),
        "trained_vs_scalar_gd_correlation": float(np.corrcoef(gd, trained)[0, 1]),
        "mesa_forward": mesa_parity(rng),
    }
    (ROOT / "mesa-reference.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report, flush=True)


if __name__ == "__main__":
    main()
