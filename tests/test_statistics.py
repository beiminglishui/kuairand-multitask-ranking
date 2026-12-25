import numpy as np
import pytest
from sklearn.metrics import average_precision_score

from kuairand_ranking.evaluation import AP, draws, effects, evaluate, groups


def test_gauc_and_ap():
    u = np.array([0, 0, 1, 1, 1, 2])
    y = np.array([1, 0, 0, 0, 1, 1])
    p = np.array([1.0, 0.0, 0.5, 0.5, 0.5, 0.0])
    result, _ = evaluate(u, np.column_stack((y, y)), np.column_stack((p, p)), 3)
    assert result["gauc"] == pytest.approx((2 + 1.5) / 5)
    assert result["valid_users"] == 2 and result["excluded"] == 1
    assert result["coverage"] == pytest.approx(5 / 6)
    assert result["ap"] == pytest.approx((1 + 2 / 4 + 3 / 6) / 3)
    assert result["ap"] == pytest.approx(average_precision_score(y, p))


def test_user_draws_match_explicit_copies():
    u = np.repeat(np.arange(4), 3)
    y = np.tile([1, 0, 0], 4)
    p = np.array([1, 0, 0, 3, 3, 2, 2, 3, 4, 5, 6, 6], float)
    _, samples = evaluate(u, np.column_stack((y, y)), np.column_stack((p, p)), 4, 9, 20)
    duplicate = False
    for i, w in enumerate(draws(4, 20, 9)):
        duplicate |= w.max() > 1
        ix = np.repeat(np.arange(len(y)), w[u])
        assert samples[i, 1] == pytest.approx(average_precision_score(y[ix], p[ix]))
        assert samples[i, 0] == pytest.approx(w @ np.array([1, 0.75, 0, 0]) / 4)
    assert duplicate
    assert AP(u, np.zeros_like(y), p).value() == 0.0


def test_effects_and_ties():
    e = effects(dict(C0=1.0, C1=4.0, D0=2.0, D1=8.0))
    assert e == dict(
        retrieval=2.5, pcgrad=4.5, interaction=3.0, D0_C0=1.0, D1_C1=4.0, C1_C0=3.0, D1_D0=6.0
    )
    masks = groups(np.array([-1.0, 1.0, 0.1, 0.6, 1.0]), np.array([0, 1, 4, 4, 5]), 4, [0.2, 1.0])
    np.testing.assert_equal(np.stack(list(masks.values())), np.eye(5, dtype=bool))
