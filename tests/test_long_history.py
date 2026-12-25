from dataclasses import replace

import numpy as np

from kuairand_ranking.config import load
from kuairand_ranking.features import build
from kuairand_ranking.retrieval import Index, select


def test_deep_history_and_controlled_budget():
    c = load()
    n = 10101
    x = np.full((n, 13), -1, np.int64)
    x[:, 0] = 7
    x[:, 1] = np.arange(n) % 3
    x[:, 4] = np.arange(n)
    x[:, 5] = c.days[1]
    x[:, 6] = 0
    x[[0, 49, 50, 51, n - 1], 2] = 33
    x[[49, 50, 52, n - 1], 9] = 4
    s = build(x, c)
    q = np.array([n - 1])
    ids = Index(s).candidates(q, c)
    valid = ids[ids >= 0]
    assert valid.min() == 50 and valid.max() == 10049
    assert {50, 51, 52} <= set(valid)
    assert len(set(valid)) == len(valid)
    assert not set(s.short_ids(q, c)[0]).intersection(valid)
    scores = np.random.default_rng(2).normal(size=(*ids.shape, 2))
    (a, b), d = select(ids, scores, c, "D")
    assert a.shape == b.shape == (1, 128)
    (_, shared), m = select(ids, scores, c, "C", "quota")
    assert set(a[0, :64]) | set(b[0, :64]) <= set(shared[0])
    assert m["scored"] == d["scored"] == select(ids, scores, c, "B")[1]["scored"]
    assert (Index(s).candidates(q, replace(c, lookback=1)) >= 0).sum() == 1
