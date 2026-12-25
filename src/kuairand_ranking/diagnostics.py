"""Post-training, pre-projection gradient measurements on matched Jaccard strata."""

from itertools import chain
from pathlib import Path

import numpy as np
import torch

from .config import Settings, write
from .evaluation import groups
from .features import DAY, Shard
from .gradients import backward, gate_stats, summarize
from .models import Ranker, batch, losses
from .retrieval import cache_path, cached, chunks, select


def grouped(
    c: Settings,
    paths: list[Path],
    root: Path,
    arm: str,
    fusion: str,
    model: Ranker,
    cuts: list,
    dest: Path,
) -> None:
    """Use a fixed ordered sample of full batches per stratum, never update on diagnostic rows."""
    from collections import defaultdict

    output = dest / "group_diagnostics.json"
    if output.exists():
        return
    saved = defaultdict(list)
    pending = defaultdict(list)

    def combine(rows):
        first = rows[0]
        if isinstance(first, torch.Tensor):
            return torch.cat(rows, dim=0)
        if isinstance(first, dict):
            return {k: combine([row[k] for row in rows]) for k in first}
        return [combine([row[i] for row in rows]) for i in range(len(first))]

    model.eval()
    blocks = model.blocks()
    for fold in c.folds()[:-1]:
        for path in paths:
            if len(saved) == 5 and all(len(v) >= c.diagnostic_batches for v in saved.values()):
                break
            d = cache_path(root, fold, path)
            if not (d / "ready.json").exists():
                continue
            s = Shard.open(path)
            rows, ids, values = cached(c, d, s)
            eligible = np.flatnonzero(s.x[rows, DAY] < c.days[2] - c.delay + 1)
            for ix in chunks(eligible, c.batch):
                hist, meta = select(ids[ix], values[ix], c, arm, fusion)
                for name, mask in groups(meta["jac"], meta["base"], c.k, cuts).items():
                    if len(saved[name]) >= c.diagnostic_batches:
                        continue
                    pos = np.flatnonzero(mask)
                    while len(pos) and len(saved[name]) < c.diagnostic_batches:
                        remaining = c.batch - sum(len(x[0]) for x in pending[name])
                        take, pos = pos[:remaining], pos[remaining:]
                        q = rows[ix[take]]
                        b = batch(s, q, tuple(a[take] for a in hist), c)
                        pending[name].append(([(path.name, int(i)) for i in q], b))
                        if len(take) == remaining:
                            members = list(chain.from_iterable(x[0] for x in pending[name]))
                            data = combine([x[1] for x in pending[name]])
                            pending[name].clear()
                            model.zero_grad(set_to_none=True)
                            pred, gates = model(data)
                            y = data["labels"]
                            stats = backward(losses(pred, y, c), blocks, False, True)
                            saved[name].append(
                                dict(
                                    ids=members,
                                    blocks=stats,
                                    gates=gate_stats(gates),
                                    valid=(y >= 0).sum(0).tolist(),
                                    positive=(y == 1).sum(0).tolist(),
                                )
                            )
                if len(saved) == 5 and all(len(v) >= c.diagnostic_batches for v in saved.values()):
                    break
    model.zero_grad(set_to_none=True)
    write(output, {k: dict(records=v, summary=summarize(v)) for k, v in saved.items()})
