"""Bounded DuckDB CSV ingestion followed by independent, restartable user shards."""

import os
from pathlib import Path

import duckdb
import numpy as np

from .config import Settings, manifest, read, write
from .features import DAY, RAND, build


def split(days: np.ndarray, c: Settings) -> np.ndarray:
    return np.searchsorted(c.days, days, side="right") - 1


def sources(c: Settings) -> list[Path]:
    base = Path(c.raw)
    logs = sorted([*base.glob("log_standard_*27k*.csv"), *base.glob("log_random_*27k*.csv")])
    if not logs:
        raise FileNotFoundError(f"Missing KuaiRand log files at {base}")
    if not c.synthetic:
        required = {"log_random_4_22_to_5_08_27k.csv"} | {
            f"log_standard_{period}_27k_part{i}.csv"
            for period in ("4_08_to_4_21", "4_22_to_5_08")
            for i in (1, 2)
        }
        if {f.name for f in logs} != required:
            raise ValueError(
                "Expected official 27K filenames and all four standard parts plus one random file"
            )
    return [*logs, base / "video_features_basic_27k.csv"]


def quote(value) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def partition(c: Settings, files: list[Path]) -> None:
    """Use stable source ids even when parallel readers deliver rows out of order."""
    stage = c.root / "partition"
    with duckdb.connect() as db:
        db.execute(
            f"SET memory_limit={quote(c.memory)}; SET threads={c.threads}; SET preserve_insertion_order=true; SET partitioned_write_max_open_files=64; SET temp_directory={quote(c.root / 'spill')}"
        )

        def columns(f):
            return {
                a[0]
                for a in db.execute(
                    f"DESCRIBE SELECT * FROM read_csv({quote(f)},header=true,all_varchar=true)"
                ).fetchall()
            }

        parts = []
        for n, f in enumerate(files[:-1]):
            names = columns(f)
            rand = int(f.name.startswith("log_random_"))

            def label(name, names=names):
                if name not in names:
                    return "-1"
                return f"CASE WHEN {name} IN ('0','1') THEN {name}::INT ELSE -1 END"

            tab = "coalesce(try_cast(tab as BIGINT),-1)" if "tab" in names else "-1"
            flag = (
                f"CASE WHEN coalesce(is_rand::INT,{rand})={rand} THEN {rand} ELSE -1 END"
                if "is_rand" in names
                else str(rand)
            )
            parts.append(f"""SELECT user_id::BIGINT u,video_id::BIGINT v,{tab} scene,
                time_ms::BIGINT ms,date::INT dt,{flag} rnd,{label("long_view")} lv,{label("is_like")} lk,
                {n} src,ordinality line_no FROM read_csv({quote(f)},header=true,all_varchar=true) WITH ORDINALITY""")
        # A small, typed content dimension. Fail on duplicate keys to avoid multiplying rows.
        names = columns(files[-1])
        author = "coalesce(try_cast(author_id as BIGINT),-1)" if "author_id" in names else "-1"
        tag = "tag" if "tag" in names else "NULL::VARCHAR"
        db.execute(f"""CREATE TEMP TABLE videos AS SELECT video_id::BIGINT v,{author} a,{tag} tags
                     FROM read_csv({quote(files[-1])},header=true,all_varchar=true)""")
        if db.execute("SELECT v FROM videos GROUP BY v HAVING count(*)>1 LIMIT 1").fetchone():
            raise ValueError("duplicate video")
        db.execute(f"""COPY (WITH logs AS ({" UNION ALL ".join(parts)})
            SELECT u,v,coalesce(a,-1) a,scene,ms,
            (ms+{c.offset_hours * 3600000})//86400000 AS d,rnd,lv,lk,tags,dt,src,line_no,(u//{c.user_mod})%{c.shards} AS bucket
            FROM logs LEFT JOIN videos USING(v) WHERE u%{c.user_mod}=0 OR u IS NULL ORDER BY bucket)
            TO {quote(stage)} (FORMAT parquet, PARTITION_BY(bucket), COMPRESSION zstd, OVERWRITE_OR_IGNORE)""")
    os.replace(stage, c.root / "raw_parts")


def prepare(c: Settings) -> list[Path]:
    files = sources(c)
    manifest(c, files)
    root = c.root
    if not (root / "raw_parts").exists():
        # A retry uses a fresh directory so stale Parquet parts cannot enter a run.
        if (root / "partition").exists():
            import uuid

            (root / "partition").rename(root / ("interrupted-" + uuid.uuid4().hex))
        partition(c, files)
    paths = []
    for part in sorted((root / "raw_parts").glob("bucket=*")):
        path = root / "shards" / part.name
        if not (path / "ready.json").exists():
            with duckdb.connect() as db:
                db.execute(f"SET memory_limit={quote(c.memory)};SET threads={c.threads}")
                tags = ",".join(
                    f"coalesce(taglist[{i}],-1) t{i}" for i in range(1, c.tag_limit + 1)
                )
                result = db.execute(f"""WITH data AS (SELECT *,
                list_sort(list_distinct(list_filter(list_transform(string_split(tags,','),z->try_cast(z AS BIGINT)),z->z>=0))) taglist
                FROM read_parquet({quote(part / "*.parquet")}))
                SELECT u,v,a,scene,ms,d,rnd,lv,lk,{tags},
                strftime(DATE '1970-01-01'+d::INT,'%Y%m%d')::INT=dt AS aligned
                FROM data WHERE d>={c.days[0]} AND d<{c.days[-1]} OR d IS NULL
                ORDER BY u,ms,src,line_no""").fetchnumpy()
            if any(np.ma.is_masked(a) for a in result.values()) or not result.pop("aligned").all():
                raise ValueError("Null keys or date/time_ms mismatch. Check offset_hours.")
            x = np.column_stack(list(result.values())).astype("int64")
            if not len(x):
                continue
            if (x[:, :2] < 0).any() or not np.isin(x[:, RAND], [0, 1]).all():
                raise ValueError("invalid user/video/is_rand")
            build(x, c).save(path)
            counts = np.bincount(split(x[:, DAY], c) * 2 + x[:, RAND], minlength=8)
            write(path / "ready.json", dict(rows=len(x), counts=counts.tolist()))
        paths.append(path)
    if not paths:
        raise ValueError("No rows in configured dates")
    totals = np.sum([read(p / "ready.json")["counts"] for p in paths], axis=0)
    write(
        root / "coverage.json",
        dict(zip(("history", "train", "validation", "test"), totals.reshape(4, 2).tolist())),
    )
    if not all(totals[[2, 4, 6]]):
        raise ValueError("Missing standard train, validation or test data")
    return paths
