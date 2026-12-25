"""Point-in-time features. Indexes below refer to columns in a single user shard."""

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import Settings

U, V, A, T, MS, DAY, RAND, L, P, TAGS = range(10)
WINDOWS = (1, 3, 7)
ROLL_DIM = 6 * len(WINDOWS)


@dataclass
class Shard:
    x: np.ndarray
    eligible: np.ndarray
    bounds: np.ndarray
    rolling: np.ndarray

    @classmethod
    def open(cls, path: Path):
        return cls(*(np.load(path / (k + ".npy"), mmap_mode="r") for k in cls.__annotations__))

    def save(self, path: Path):
        path.mkdir(parents=True, exist_ok=True)
        for key, value in vars(self).items():
            np.save(path / key, value)

    def short_ids(self, q: np.ndarray, c: Settings) -> np.ndarray:
        start, end = self.bounds[q].T
        pos = end[:, None] - 1 - np.arange(c.short)
        out = np.full(pos.shape, -1, dtype=np.int32)
        valid = pos >= start[:, None]
        out[valid] = self.eligible[pos[valid]]
        return out


def runs(values: np.ndarray):
    edges = np.r_[0, np.flatnonzero(values[1:] != values[:-1]) + 1, len(values)]
    return zip(edges[:-1], edges[1:])


def build(x: np.ndarray, c: Settings) -> Shard:
    """Compute one eligibility prefix per timestamp and per-user calendar aggregates."""
    eligible = np.flatnonzero((x[:, RAND] == 0) | c.random_history).astype(np.int32)
    bounds = np.zeros((len(x), 2), np.int32)
    rolling = np.zeros((len(x), ROLL_DIM), np.float32)
    for lo, hi in runs(x[:, U]):
        ix = np.searchsorted(eligible, [lo, hi])
        ids = eligible[slice(*ix)]
        bounds[lo:hi, 0] = ix[0]
        bounds[lo:hi, 1] = ix[0] + np.searchsorted(x[ids, MS], x[lo:hi, MS], side="left")
        # Exposure counters use complete previous days. Numerators and denominators
        # are added together only after labels mature.
        days = {}
        for i, j in runs(x[lo:hi, DAY]):
            rows = x[lo + i : lo + j]
            day = rows[0, DAY]
            authors, tags = Counter(), Counter()
            counts = np.zeros((2, 2), np.int64)
            for ago in range(1, 8):
                if day - ago in days:
                    a, t, feedback = days[day - ago]
                    authors.update(a)
                    tags.update(t)
                    if c.feedback and ago >= c.delay:
                        counts += feedback
                if ago not in WINDOWS:
                    continue
                block = rolling[
                    lo + i : lo + j, WINDOWS.index(ago) * 6 : WINDOWS.index(ago) * 6 + 6
                ]
                block[:, 0] = np.log1p([authors[v] for v in rows[:, A]])
                block[:, 1] = np.log1p([sum(tags[v] for v in r) for r in rows[:, TAGS:]])
                block[:, 2:4] = counts[0] / np.maximum(1, counts[1])
                block[:, 4:] = np.log1p(counts[1])
            seen = rows if c.random_history else rows[rows[:, RAND] == 0]
            y = seen[:, L : P + 1]
            days[day] = (
                Counter(v for v in seen[:, A] if v >= 0),
                Counter(v for v in seen[:, TAGS:].flat if v >= 0),
                np.stack([(y == 1).sum(0), (y >= 0).sum(0)]),
            )
            days.pop(day - 7, None)
    return Shard(x, eligible, bounds, rolling)


def sequences(
    s: Shard, q: np.ndarray, ids: np.ndarray, c: Settings
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return item columns, [log age, two outcomes, two known bits] and padding mask."""
    valid = ids >= 0
    h = s.x[ids.clip(min=0)]
    h[~valid] = -1
    known = (h[:, :, L : P + 1] >= 0) & (
        (s.x[q, DAY, None] - h[:, :, DAY] >= c.delay) & valid & c.feedback
    )[:, :, None]
    age = np.log1p((s.x[q, MS, None] - h[:, :, MS]).clip(min=0) / 1000)
    aux = np.concatenate([age[:, :, None], np.where(known, h[:, :, L : P + 1], 0), known], axis=2)
    return item_columns(h), np.where(valid[:, :, None], aux, 0).astype("float32"), valid


def item_columns(rows: np.ndarray) -> np.ndarray:
    return np.concatenate((rows[..., V : A + 1], rows[..., TAGS:]), axis=-1)
