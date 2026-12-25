"""Inverted postings, chronological scorer updates and deterministic Top-K."""

import hashlib
import os
from bisect import bisect_left
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .config import ARMS, Settings, read, seed_all, write
from .features import DAY, MS, RAND, TAGS, A, L, Shard, U, V, sequences


class Index:
    """Postings contain positions in the eligible stream. Each lookup is bounded by a strict prefix."""

    def __init__(self, s: Shard):
        self.s = s
        self.post = defaultdict(list)
        for pos, i in enumerate(s.eligible):
            row = s.x[i]
            for j, key in enumerate([row[A], *row[TAGS:]]):
                if key >= 0:
                    self.post[row[U], min(j, 1), key].append(pos)

    def candidates(self, q: np.ndarray, c: Settings) -> np.ndarray:
        """B extends the base prefix up to twice its realized size, without duplicates."""
        out = np.full((len(q), 2 * c.pool), -1, np.int32)
        for b, i in enumerate(q):
            row = self.s.x[i]
            lo, end = self.s.bounds[i]
            stop = int(end) - c.short
            lo = max(int(lo), stop - c.lookback)
            if stop <= lo:
                continue
            match = set()
            for j, key in enumerate([row[A], *row[TAGS:]]):
                if key < 0:
                    continue
                arr = self.post.get((row[U], min(j, 1), key), ())
                right = bisect_left(arr, stop)
                left = max(bisect_left(arr, lo, 0, right), right - c.pool)
                match.update(arr[left:right])
            nearest = range(stop - 1, max(lo, stop - c.recent) - 1, -1)
            ids = list(dict.fromkeys([*nearest, *sorted(match, reverse=True)]))[: c.pool]
            if not ids:
                ids = [stop - 1]
            total = min(stop - lo, len(ids) * 2)
            set_ids = set(ids)
            extra = [p for p in range(stop - 1, stop - total - 1, -1) if p not in set_ids][
                : total - len(ids)
            ]
            out[b, : len(ids)] = self.s.eligible[ids]
            out[b, c.pool : c.pool + len(extra)] = self.s.eligible[extra]
        return out


def masked_softmax(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return torch.softmax(x.masked_fill(~mask, torch.finfo(x.dtype).min), -1) * mask


class Scorer(nn.Module):
    """Single-task MIL: the attention logit ranks evidence, a separate head predicts the label."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(8, 16), nn.SiLU(), nn.Linear(16, 2))

    def forward(self, pairs: torch.Tensor, valid: torch.Tensor):
        logits, value = self.net(pairs).unbind(-1)
        return logits, (masked_softmax(logits, valid) * value).sum(1)

    def freeze(self):
        return self.eval().requires_grad_(False)


def pair_features(s: Shard, q: np.ndarray, ids: np.ndarray, c: Settings):
    """Candidate match signals are exact raw-id comparisons, never bucket collisions."""
    h, aux, valid = sequences(s, q, ids, c)
    target = s.x[q]
    matches = [
        (h[:, :, j] == target[:, col, None]) & (h[:, :, j] >= 0) for j, col in enumerate([V, A])
    ]
    tags = h[:, :, 2:, None]
    matches.append(((tags == target[:, None, None, TAGS:]) & (tags >= 0)).any((2, 3)))
    values = np.concatenate((np.stack(matches, -1), aux), axis=-1)
    return torch.as_tensor(values, device=c.device), torch.as_tensor(valid, device=c.device)


@torch.no_grad()
def score(models: list[Scorer], s: Shard, q: np.ndarray, ids: np.ndarray, c: Settings, cold=False):
    if cold:
        scores = -np.log1p(np.maximum(0, s.x[q, MS, None] - s.x[ids.clip(min=0), MS])).astype(
            np.float32
        )
        scores[ids < 0] = 0
        return np.stack([scores, scores], axis=2)
    pairs, valid = pair_features(s, q, ids, c)
    out = [models[0](pairs, valid)[0], models[1](pairs[:, : c.pool], valid[:, : c.pool])[0]]
    return torch.stack([out[0], nn.functional.pad(out[1], (0, c.pool))], -1).cpu().numpy()


def chunks(a: np.ndarray, n: int):
    for i in range(0, len(a), n):
        yield a[i : i + n]


def save_state(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    torch.save(state, tmp)
    os.replace(tmp, path)


def frozen(path: Path, c: Settings) -> list[Scorer]:
    models = []
    for name in ("view", "like"):
        model = Scorer().to(c.device)
        model.load_state_dict(
            torch.load(path / (name + ".pt"), map_location=c.device, weights_only=True)["model"]
        )
        models.append(model.freeze())
    return models


def query_rows(s: Shard, c: Settings, start: int, end: int) -> np.ndarray:
    day = s.x[:, DAY]
    return np.flatnonzero((day >= start) & (day < end) & ((s.x[:, RAND] == 0) | (day >= c.days[3])))


def cache_path(root: Path, start: int, shard: Path) -> Path:
    return root / str(start) / shard.name


def materialize(
    c: Settings, s: Shard, rows: np.ndarray, locked: list[Scorer], cold: bool, dest: Path | None
):
    """Use memory maps for a persistent cache, or bounded shard-local arrays for replay."""

    def alloc(name, dtype, shape):
        if dest is None:
            return np.empty(shape, dtype=dtype)
        return np.lib.format.open_memmap(dest / (name + ".npy"), "w+", dtype, shape=shape)

    idx = Index(s)
    shape = (len(rows), 2 * c.pool)
    ids = alloc("ids", np.int32, shape)
    scores = alloc("scores", np.float32, (*shape, 2))
    for b in chunks(np.arange(len(rows)), c.batch):
        ids[b] = idx.candidates(rows[b], c)
        scores[b] = score(locked, s, rows[b], ids[b], c, cold)
    h = hashlib.sha256()
    for arr in (rows, ids, scores):
        if dest is not None and isinstance(arr, np.memmap):
            arr.flush()
        h.update(arr)
    return ids, scores, h.hexdigest()


def cached(c: Settings, dest: Path, s: Shard):
    rows = np.load(dest / "rows.npy", mmap_mode="r")
    if c.cache_scores:
        return (
            rows,
            np.load(dest / "ids.npy", mmap_mode="r"),
            np.load(dest / "scores.npy", mmap_mode="r"),
        )
    cold = read(dest.parent / "complete.json")["cold"]
    ids, scores, fp = materialize(c, s, rows, frozen(dest.parent, c), cold, None)
    if fp != read(dest / "ready.json")["fingerprint"]:
        raise ValueError("Replay changed candidate IDs or scores. Use persistent scores.")
    return rows, ids, scores


def pretrain(c: Settings, paths: list[Path], seed: int) -> Path:
    """Update once on each newly mature training slice. Freeze snapshots before scoring a fold."""
    seed_all(seed)
    root = c.root / str(seed) / "scores"
    models = [Scorer().to(c.device) for _ in range(2)]
    opts = [torch.optim.Adam(m.parameters(), lr=c.lr) for m in models]
    trained_until = c.days[1]
    for start in c.folds():
        stop = min(start + c.fold_days, c.days[2]) if start < c.days[2] else c.days[-1]
        cutoff = max(c.days[1], start - c.delay + 1)
        folder = root / str(start)
        if (folder / "complete.json").exists():
            trained_until = cutoff
            continue
        if trained_until > c.days[1]:
            previous = c.folds()[c.folds().index(start) - 1]
            for m, opt, name in zip(models, opts, ("view", "like")):
                state = torch.load(
                    root / str(previous) / (name + ".pt"), map_location=c.device, weights_only=True
                )
                m.load_state_dict(state["model"])
                opt.load_state_dict(state["opt"])
        if cutoff > trained_until:
            for path in paths:
                s = Shard.open(path)
                idx = None
                for q in chunks(query_rows(s, c, trained_until, cutoff), c.batch):
                    if idx is None:
                        idx = Index(s)
                    ids = idx.candidates(q, c)[:, : c.pool]
                    pairs, valid = pair_features(s, q, ids, c)
                    for task, (model, opt) in enumerate(zip(models, opts)):
                        y = torch.as_tensor(s.x[q, L + task], device=c.device)
                        use = (y >= 0) & valid.any(1)
                        if not use.any():
                            continue
                        opt.zero_grad(set_to_none=True)
                        _, pred = model(pairs[use], valid[use])
                        nn.functional.binary_cross_entropy_with_logits(
                            pred, y[use].float()
                        ).backward()
                        opt.step()
        for m, opt, name in zip(models, opts, ("view", "like")):
            save_state(folder / (name + ".pt"), dict(model=m.state_dict(), opt=opt.state_dict()))
        locked = frozen(folder, c)
        for path in paths:
            dest = cache_path(root, start, path)
            if (dest / "ready.json").exists():
                continue
            s = Shard.open(path)
            rows = query_rows(s, c, start, stop)
            if not len(rows):
                continue
            dest.mkdir(exist_ok=True, parents=True)
            np.save(dest / "rows.npy", rows)
            fingerprint = materialize(
                c, s, rows, locked, cutoff == c.days[1], dest if c.cache_scores else None
            )[2]
            write(dest / "ready.json", dict(n=len(rows), fingerprint=fingerprint))
        write(
            folder / "complete.json",
            dict(train_end_exclusive=cutoff, start=start, stop=stop, cold=cutoff == c.days[1]),
        )
        trained_until = cutoff
    return root


def gather(a: np.ndarray, order: np.ndarray) -> np.ndarray:
    return np.take_along_axis(a, order, axis=1)


def select(ids: np.ndarray, scores: np.ndarray, c: Settings, arm: str, fusion: str = "rrf"):
    """Stable descending score, event id ascending on ties. Padding ranks last."""
    if arm not in ARMS:
        raise ValueError(arm)
    base = ids[:, : c.pool]
    m = (base >= 0).sum(1)

    def order(raw, values):
        clean = np.where(np.isfinite(values), values, -1e30).astype(np.float64)
        return np.lexsort((raw, -clean, raw < 0), axis=1)

    x, y = scores[:, : c.pool].transpose(2, 0, 1)
    a, b = order(base, x), order(base, y)
    left, right = gather(base, a[:, : c.k]), gather(base, b[:, : c.k])
    # Counting intersections by event id avoids a batch x K x K tensor.
    overlap = np.fromiter(
        (len(set(vec[vec >= 0]).intersection(r)) for vec, r in zip(left, right)), int, len(ids)
    )
    k = np.minimum(m, c.k)
    union = 2 * k - overlap
    jac = np.divide(overlap, union, out=np.full(len(ids), -1.0), where=union > 0)
    actual = m.copy()
    if arm == "B":
        left = gather(ids, order(ids, scores[:, :, 0])[:, : c.k])
        actual = (ids >= 0).sum(1)
        right = left
    elif arm in ("A", "Single", "Matched"):
        right = left
    elif arm.startswith("C"):

        def rank(o):
            return 1 / (61 + np.argsort(o, axis=1))

        def norm(v):
            ok = np.isfinite(v) & (base >= 0)
            data = np.where(ok, v, 0).astype(float)
            low = np.where(ok, v, np.inf).min(1, keepdims=True)
            high = np.where(ok, v, -np.inf).max(1, keepdims=True)
            low = np.where(ok.any(1, keepdims=True), low, 0)
            return np.where(ok, (data - low) / np.maximum(high - low, 1e-12), -1)

        u, v = (norm(x), norm(y)) if fusion == "norm" else (rank(a), rank(b))
        fused = c.alpha * u + (1 - c.alpha) * v
        if fusion == "quota":
            reserved = (np.argsort(a, axis=1) < c.k // 2) | (np.argsort(b, axis=1) < c.k // 2)
            fused += reserved * 2
        elif fusion not in ("norm", "rrf"):
            raise ValueError(fusion)
        left = right = gather(base, order(base, fused)[:, : c.k])
    elif arm == "Swap":
        left, right = right, left
    elif arm not in ("D", "D0", "D1"):
        raise ValueError(arm)
    dual = arm.startswith(("C", "D")) or arm == "Swap"
    return (left, right), dict(
        pool=actual,
        scored=actual * (2 if dual else 1),
        shortfall=actual < c.k,
        unique=union if arm.startswith("D") or arm == "Swap" else np.minimum(actual, c.k),
        budget_gap=actual < 2 * m if arm == "B" else np.zeros(len(m), bool),
        jac=jac,
        base=m,
    )
