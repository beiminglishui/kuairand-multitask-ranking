"""Exact tied-threshold AP and user-weighted AUC. One sort per model and stratum."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from .features import runs


def auc_components(u: np.ndarray, y: np.ndarray, p: np.ndarray, n: int):
    """Per-user numerator/denominator. u holds compact user indices."""
    order = np.argsort(u, kind="stable")
    num, den = np.zeros(n), np.zeros(n)
    u, y, p = u[order], y[order], p[order]
    for i, j in runs(u):
        if j == i or y[i:j].min() == y[i:j].max():
            continue
        num[u[i]] = roc_auc_score(y[i:j], p[i:j].astype(np.float64)) * (j - i)
        den[u[i]] = j - i
    return num, den


class AP:
    """Store end-of-tie cutoffs only where recall increases."""

    def __init__(self, u: np.ndarray, y: np.ndarray, p: np.ndarray):
        order = np.argsort(-p, kind="stable")
        p = p[order]
        self.users = u[order]
        pos = np.flatnonzero(y[order] == 1)
        self.positive = self.users[pos]
        if len(pos):
            thresholds, last = np.unique(p[pos], return_counts=True)
            self.end = len(p) - np.searchsorted(p[::-1], thresholds[::-1], side="left") - 1
            self.count = last[::-1].cumsum() - 1

    def value(self, w: np.ndarray | None = None) -> float | None:
        if len(self.users) == 0:
            return None
        if w is None:
            if not len(self.positive):
                return 0.0
            total, hit = self.end + 1, self.count + 1
        else:
            docs = w[self.users].cumsum()
            if docs[-1] == 0:
                return None
            if not len(self.positive):
                return 0.0
            total = docs[self.end]
            hit = w[self.positive].cumsum()[self.count]
        if not hit[-1]:
            return 0.0
        return float(np.sum(np.diff(hit, prepend=0) * hit / np.maximum(1, total)) / hit[-1])


def draws(users: int, reps: int, seed: int):
    """Reinitialize the same stream for every arm and subgroup. Never redraw per subgroup."""
    rng = np.random.default_rng(seed)
    for _ in range(reps):
        yield np.bincount(rng.integers(users, size=users), minlength=users).astype(np.int32)


def evaluate(u: np.ndarray, y: np.ndarray, p: np.ndarray, n: int, seed: int = 0, reps: int = 0):
    if not np.isfinite(p).all():
        raise ValueError("Nonfinite predictions")
    view = y[:, 0] >= 0
    like = y[:, 1] >= 0
    num, den = auc_components(u[view], y[view, 0], p[view, 0], n)
    valid = int((den > 0).sum())
    users = len(np.unique(u[view]))

    def gauc(weights):
        d = den @ weights
        return float((num @ weights) / d) if d else None

    result = dict(
        rows=len(y),
        view_n=int(view.sum()),
        view_users=users,
        valid_users=valid,
        excluded=users - valid,
        user_fraction=valid / users if users else None,
        coverage=den.sum() / view.sum() if view.any() else None,
        gauc=gauc(np.ones(n)),
    )
    ap = None
    if p.shape[1] == 2:
        ap = AP(u[like], y[like, 1], p[like, 1])
        result.update(
            ap=ap.value(),
            like_n=int(like.sum()),
            like_rate=y[like, 1].mean() if like.any() else None,
        )
        if 0 < like.sum() <= 100000 and result["like_rate"]:
            np.testing.assert_allclose(
                result["ap"],
                average_precision_score(y[like, 1], p[like, 1].astype(np.float64)),
                rtol=1e-12,
            )
    sampled = np.full((reps, 2), np.nan)
    for i, w in enumerate(draws(n, reps, seed)):
        sampled[i] = gauc(w), ap.value(w) if ap else None
    return result, sampled


def effects(a: dict) -> dict:
    """Works on both scalar estimates and aligned replicate vectors."""
    c, d, e, f = [a[k] for k in ("C0", "D0", "C1", "D1")]
    return dict(
        retrieval=((d - c) + (f - e)) / 2,
        pcgrad=((e - c) + (f - d)) / 2,
        interaction=(f - d) - (e - c),
        D0_C0=d - c,
        D1_C1=f - e,
        C1_C0=e - c,
        D1_D0=f - d,
    )


def interval(point: float, samples: np.ndarray) -> dict:
    values = samples[np.isfinite(samples)]
    return dict(
        value=float(point) if np.isfinite(point) else None,
        valid=len(values),
        ci95=np.quantile(values, [0.025, 0.975]).tolist()
        if np.isfinite(point) and len(values)
        else None,
    )


def contrasts(series: dict) -> dict:
    out = {}

    def add(name, v):
        out[name] = interval(v[0], v[1:])

    if {"C0", "C1", "D0", "D1"} <= series.keys():
        for name, v in effects(series).items():
            add(name, v)
    for a, b in (
        ("A", "Single"),
        ("A", "Matched"),
        ("B", "A"),
        ("C0", "B"),
        ("D0", "C0"),
        ("D0", "Swap"),
        ("D1", "A"),
        ("D1", "Single"),
    ):
        if {a, b} <= series.keys():
            diff = series[a] - series[b]
            add(f"{a}_{b}", diff)
            if a == "D1":
                add(
                    f"{a}_{b}_relative",
                    np.divide(
                        diff, series[b], out=np.full_like(diff, np.nan), where=series[b] != 0
                    ),
                )
    return out


def groups(j: np.ndarray, m: np.ndarray, k: int, cuts: list) -> dict:
    full = m >= k
    return dict(
        empty=m == 0,
        short=(m > 0) & ~full,
        low=full & (j <= cuts[0]),
        middle=full & (j > cuts[0]) & (j < cuts[1]),
        high=full & (j >= cuts[1]) & (j > cuts[0]),
    )
