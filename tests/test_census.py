import numpy as np

from atlas.census.analyze import mcnemar, retrieval, seed_center, standardize
from atlas.census.zoo import CATEGORY, convert, torch_name


def test_jax_kernels_become_torch_weights_with_their_biases():
    arrays = {
        "blk/attn/q": np.arange(6, dtype=np.float32).reshape(2, 3),
        "blk/attn/bq": np.zeros(3, dtype=np.float32),
        "E": np.ones((5, 4), dtype=np.float32),
    }
    state = convert(arrays)
    assert set(state) == {"block.attn.q.weight", "block.attn.q.bias", "E_embedding.weight"}
    assert tuple(state["block.attn.q.weight"].shape) == (3, 2)
    assert np.array_equal(state["block.attn.q.weight"].numpy(), arrays["blk/attn/q"].T)
    assert tuple(state["E_embedding.weight"].shape) == (5, 4)
    assert torch_name("blk/b", {"b"}) == ("block.b.weight", True)


def test_categories_cover_the_thirty_clrs_algorithms():
    assert len(CATEGORY) == 30
    assert len(set(CATEGORY.values())) == 8


def test_retrieval_excludes_the_query_and_seed_centering_removes_shared_offsets():
    x = np.array([[1.0, 0], [0.9, 0.1], [0, 1.0], [0.1, 0.9]])
    hits, ap = retrieval(standardize(x), standardize(x), list("aabb"), list("aabb"), True)
    assert hits.all() and ap == 1.0
    centered = seed_center(np.array([[5.0, 1], [5.0, 3], [9.0, 1], [9.0, 3]]), [0, 0, 1, 1])
    assert np.allclose(centered[:, 0], 0)
    assert mcnemar([True, True, False], [False, False, False])[0] == 0.5


def test_census_invariants_are_exact_under_the_verified_symmetries_and_not_under_a_broken_one():
    from atlas.census.invariants import invariants
    from atlas.census.symmetry import KINDS, permute

    rng = np.random.default_rng(0)
    D, M, h = 8, 6, 4
    shapes = {"blk/a": (D, D), "blk/b": (D, D), "blk/g": (D, D), "blk/o": (D, D), "blk/f1": (D, M), "blk/f2": (M, D),
              "blk/ba": (D,), "blk/bb": (D,), "blk/bg": (D,), "blk/bo": (D,), "blk/bf1": (M,), "blk/bf2": (D,),
              "blk/th_t": (h,), "in30/e2": (3, D), "w_mask": (D,)}
    flat = {k: rng.normal(size=s).astype(np.float32) for k, s in shapes.items()}
    base = invariants(convert(flat))
    for kind in KINDS:
        moved = invariants(convert(permute(flat, kind, rng)))
        assert np.allclose(moved, base, atol=1e-5) == (kind != "broken"), kind


def test_canonical_order_is_the_same_for_every_symmetric_copy():
    from atlas.census.symmetry import canonical, permute

    rng = np.random.default_rng(1)
    D, M, h = 8, 6, 4
    shapes = {"blk/a": (D, D), "blk/b": (D, D), "blk/g": (D, D), "blk/o": (D, D), "blk/f1": (D, M), "blk/f2": (M, D),
              "blk/ba": (D,), "blk/bb": (D,), "blk/bg": (D,), "blk/bo": (D,), "blk/bf1": (M,), "blk/bf2": (D,),
              "blk/th_t": (h,), "in30/e2": (3, D), "w_mask": (D,)}
    flat = {k: rng.normal(size=s).astype(np.float32) for k, s in shapes.items()}
    reference = canonical(flat)
    copy = canonical(permute(flat, "all", rng))
    assert all(np.array_equal(reference[k], copy[k]) for k in reference)
