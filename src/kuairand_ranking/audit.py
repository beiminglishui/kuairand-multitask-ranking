"""Materialize per-request selections on demand without duplicating them for every epoch."""

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .config import Settings, read
from .features import DAY, MS, RAND, Shard, U
from .retrieval import cache_path, cached, chunks, select


def export(c: Settings, paths: list[Path], arm: str, seed: int) -> None:
    run = c.root / str(seed)
    root = run / "scores"
    fusion = read(run / "validation.json")["winner"] if arm.startswith("C") else c.fusions[0]
    for fold in c.folds():
        for path in paths:
            dest = cache_path(root, fold, path)
            if not (dest / "ready.json").exists():
                continue
            s = Shard.open(path)
            rows, ids, scores = cached(c, dest, s)
            target = run / "audit" / arm / str(fold) / (path.name + ".parquet")
            if target.exists():
                continue
            target.parent.mkdir(exist_ok=True, parents=True)
            tmp = target.with_suffix(".partial")
            writer = None
            try:
                for ix in chunks(np.arange(len(rows)), 4096):
                    q = rows[ix]
                    hist, meta = select(ids[ix], scores[ix], c, arm, fusion)
                    row = dict(
                        event=q,
                        user=s.x[q, U],
                        time_ms=s.x[q, MS],
                        day=s.x[q, DAY],
                        random=s.x[q, RAND],
                        **meta,
                    )
                    for key, vec in zip(("view_ids", "like_ids"), hist):
                        if key == "like_ids" and arm in ("Single", "Matched"):
                            continue
                        row[key] = pa.FixedSizeListArray.from_arrays(
                            pa.array(vec.reshape(-1)), vec.shape[1]
                        )
                    table = pa.table(row)
                    if writer is None:
                        writer = pq.ParquetWriter(tmp, table.schema, compression="zstd")
                    writer.write_table(table)
            finally:
                if writer is not None:
                    writer.close()
            tmp.replace(target)
