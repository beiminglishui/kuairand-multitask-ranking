import csv
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from kuairand_ranking.config import read
from kuairand_ranking.data import prepare, split
from kuairand_ranking.features import DAY, MS, L, Shard, U, build, sequences
from kuairand_ranking.retrieval import Index, cached, frozen, pretrain, select


def test_dates(cfg):
    d = np.array(cfg.days)
    assert split(d, cfg).tolist() == [0, 1, 2, 3, 4]
    assert split(d - 1, cfg).tolist() == [-1, 0, 1, 2, 3]


def fixture_rows(c):
    day = c.days[1]
    # Earlier event, mature negative, tied exposures and a later event.
    return np.array(
        [
            [
                3,
                i,
                1,
                0,
                i * 100 if i != 3 else 200,
                day + d,
                int(i == 1),
                int(i != 1),
                0,
                2,
                4,
                -1,
                -1,
            ]
            for i, d in enumerate([-4, -1, 0, 0, 0])
        ]
    )


def test_snapshot_delay_and_rolling(cfg):
    x = fixture_rows(cfg)
    s = build(x, cfg)
    q = np.array([2, 3, 4])
    ids = s.short_ids(q, cfg)
    assert ids[0].tolist() == ids[1].tolist() == [1, 0, -1, -1, -1]
    h, aux, mask = sequences(s, q, ids, cfg)
    assert aux[0, 0, 1:].tolist() == [0, 0, 1, 1]
    assert not aux[-1, :2, 1:].any()
    assert mask[-1].sum() == 4
    assert s.rolling[2, 0] == pytest.approx(np.log(2))
    assert s.rolling[2, 14] == 0.5
    delayed = replace(cfg, delay=2)
    assert not sequences(s, q, ids, delayed)[1][0, 0, 1:].any()
    assert build(x, delayed).rolling[2, 4] == 0
    hidden = replace(cfg, feedback=False)
    assert not sequences(s, q, ids, hidden)[1][:, :, 1:].any()
    assert not build(x, hidden).rolling[:, 2:6].any()
    std = replace(cfg, random_history=False)
    assert build(x, std).short_ids(q, std)[0, 0] == 0
    assert build(x, std).rolling[2, 0] == 0


def test_gsu_and_fallback(cfg):
    c = replace(cfg, short=1, recent=0, pool=3, k=2)
    x = fixture_rows(c)
    ids = Index(build(x, c)).candidates(np.array([4]), c)[0]
    assert ids[:3].tolist() == [2, 1, 0]
    x[4, 2] = -1
    x[4, 9:] = -1
    ids = Index(build(x, c)).candidates(np.array([4]), c)[0]
    assert ids.tolist() == [2, -1, -1, 1, -1, -1]
    x[4, 9] = 4
    assert Index(build(x, c)).candidates(np.array([4]), c)[0, :3].tolist() == [2, 1, 0]


def test_user_bounds_and_short_long(cfg, prepared):
    paths, _ = prepared
    s = Shard.open(paths[0])
    q = np.arange(len(s.x))
    pool = Index(s).candidates(q, cfg)
    for i, (short, long) in enumerate(zip(s.short_ids(q, cfg), pool)):
        valid = long[long >= 0]
        assert len(set(valid)) == len(valid)
        assert not set(valid).intersection(short)
        assert np.all(s.x[valid, MS] < s.x[i, MS])
        assert np.all(s.x[valid, U] == s.x[i, U])


@pytest.mark.parametrize("fusion", ["rrf", "norm", "quota"])
def test_selection(fusion, cfg):
    c = replace(cfg, pool=5, k=4, recent=1)
    ids = np.full((3, 10), -1)
    ids[0, :5] = [3, 4, 2, 0, 1]
    ids[1, :2] = [3, 0]
    sc = np.zeros((*ids.shape, 2))
    sc[0, :5, 0] = np.arange(5)
    sc[0, :5, 1] = -np.arange(5)
    sc[1, 0] = [np.nan, np.inf]
    (a, b), m = select(ids, sc, c, "C0", fusion)
    (x, y), d = select(ids, sc, c, "D0")
    assert np.array_equal(a, b) and np.array_equal(m["scored"], d["scored"])
    assert np.all((x >= 0).sum(1) == (a >= 0).sum(1))
    assert m["scored"].tolist() == [10, 4, 0]
    assert d["unique"].tolist() == [5, 2, 0] and d["jac"][2] == -1
    assert a[1, 0] == 0
    assert np.array_equal(select(ids, sc, c, "Swap")[0], (y, x))
    assert select(ids, np.zeros_like(sc), c, "D1")[0][0][0].tolist() == [0, 1, 2, 3]
    if fusion == "quota":
        assert set(a[0]) == {0, 1, 3, 4}


def test_forward_freeze(cfg, prepared):
    _, root = prepared
    for start in cfg.folds():
        folder = root / str(start)
        info = read(folder / "complete.json")
        assert info["train_end_exclusive"] <= start
        assert info["cold"] == (start == cfg.days[1])
        assert all(not p.requires_grad for m in frozen(folder, cfg) for p in m.parameters())
    before = frozen(root / str(cfg.days[1]), cfg)
    after = frozen(root / str(cfg.days[2]), cfg)
    for a, b in zip(before, after):
        assert any(not torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters()))


def test_mutating_labels_and_future_preserves_oof(cfg, prepared, tmp_path):
    paths, root = prepared
    alt = replace(cfg, raw=str(tmp_path / "raw"), work=str(tmp_path / "work"), cache_scores=False)
    shutil.copytree(cfg.raw, alt.raw)
    log = next(Path(alt.raw).glob("log_standard_4_22*"))
    with log.open(newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    for r in rows:
        if int(r["date"]) >= 20220422:
            r["long_view"] = int(r["long_view"] != "1")
            r["is_like"] = int(r["is_like"] != "1")
            r["is_click"] = 1
            r["play_time_ms"] = 999
            if int(r["date"]) > 20220422:
                r["video_id"] = 999999
    with log.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=reader.fieldnames)
        w.writeheader()
        w.writerows(rows)
    other = prepare(alt)
    root2 = pretrain(alt, other, 17)
    fold = cfg.folds()[1]
    for p, t in zip(paths, other):
        x, y = Shard.open(p), Shard.open(t)
        q, ids, scores = cached(cfg, root / str(fold) / p.name, x)
        r, jds, new = cached(alt, root2 / str(fold) / t.name, y)
        use = x.x[q, DAY] == fold
        assert use.any() and np.any(x.x[q[use], L] != y.x[r[use], L])
        np.testing.assert_equal(x.rolling[q[use]], y.rolling[r[use]])
        np.testing.assert_equal(ids[use], jds[use])
        np.testing.assert_equal(scores[use], new[use])
        for a, b in zip(sequences(x, q[use], ids[use], cfg), sequences(y, r[use], jds[use], alt)):
            np.testing.assert_equal(a, b)
    with pytest.raises(ValueError, match="changed"):
        prepare(replace(alt, delay=2))
