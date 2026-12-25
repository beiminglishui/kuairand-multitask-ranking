"""Lock validation decisions before test replay. Each arm is evaluated in turn."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from .config import Settings, read, write
from .diagnostics import grouped
from .evaluation import contrasts, evaluate, groups, interval
from .retrieval import pretrain
from .training import predict, thresholds, train


def arrays(path: Path):
    reader = pq.ParquetFile(path)
    columns = [k for k in reader.schema.names if k != "ms"]
    table = reader.read(columns=columns, use_threads=False)
    cols = {k: table[k].to_numpy() for k in table.column_names}
    p = np.column_stack([cols[k] for k in ("p", "r") if k in cols])
    y = np.column_stack([cols["view"], cols["like"]])
    users, u = np.unique(cols["user"], return_inverse=True)
    return cols, p, y, u.astype(np.int32), len(users)


def analyze(c: Settings, files: dict[str, Path], cuts: list, seed: int) -> dict:
    results = {}
    series = {"gauc": {}, "ap": {}}
    group_series = {}
    fingerprint = None
    for arm, file in files.items():
        if not file.exists():
            continue
        cols, p, y, u, n = arrays(file)
        h = hashlib.sha256()
        for k in ("shard", "event", "user", "view", "like", "jac", "base"):
            h.update(np.ascontiguousarray(cols[k]))
        if fingerprint is not None and fingerprint != h.digest():
            raise ValueError("Unpaired predictions")
        fingerprint = h.digest()
        point, reps = evaluate(u, y, p, n, seed, c.bootstrap)
        for i, key in enumerate(series):
            if key in point:
                series[key][arm] = np.array([point[key], *reps[:, i]], float)
        point["budget"] = {
            k: float(cols[k].mean())
            for k in ("pool", "scored", "unique", "shortfall", "budget_gap")
        }
        results[arm] = point
        if arm in ("C0", "D0"):
            point["groups"] = {}
            for name, mask in groups(cols["jac"], cols["base"], c.k, cuts).items():
                val, boot = evaluate(
                    u[mask],
                    y[mask],
                    p[mask],
                    n,
                    seed,
                    c.bootstrap if name in ("low", "high") else 0,
                )
                point["groups"][name] = val
                for i, key in enumerate(series):
                    group_series.setdefault(name, {}).setdefault(key, {})[arm] = np.array(
                        [val[key], *boot[:, i]], float
                    )
        del cols, p, y, u
    output = dict(metrics=results, effects={k: contrasts(a) for k, a in series.items()})
    if {"C0", "D0"} <= results.keys():
        output["group_D0_C0"] = {
            name: {k: contrasts(v)["D0_C0"] for k, v in data.items()}
            for name, data in group_series.items()
        }

        def gain(key):
            d = group_series[key]["ap"]
            return d["D0"] - d["C0"]

        diff = gain("low") - gain("high")
        output["low_minus_high_ap"] = interval(diff[0], diff[1:])
    return output


def tune(c: Settings, paths: list[Path], root: Path) -> str:
    dest = root.parent / "validation.json"
    if dest.exists():
        return read(dest)["winner"]
    trials = {}
    for fusion in c.fusions:
        folder = root.parent / ("C0-" + fusion)
        m = train(c, paths, root, "C0", fusion, folder)
        val = predict(c, paths, root, m, "C0", fusion, "val", folder)
        _, p, y, u, n = arrays(val)
        result = evaluate(u, y, p, n)[0]
        if result["ap"] is None or result["gauc"] is None:
            raise ValueError("Validation metrics undefined")
        trials[fusion] = dict(**result, objective=(result["ap"] + result["gauc"]) / 2)
        del _, p, y, u, m
    winner = max(trials, key=lambda k: trials[k]["objective"])
    write(dest, dict(winner=winner, trials=trials))
    return winner


def experiment(c: Settings, paths: list[Path], seed: int) -> dict:
    root = pretrain(c, paths, seed)
    cuts = thresholds(c, paths, root)
    fusion = tune(c, paths, root) if any(k.startswith("C") for k in c.arms) else c.fusions[0]
    files = {"test": {}, "random": {}}
    for key in c.arms:
        arm = {"C": "C0", "D": "D0"}.get(key, key)
        folder = root.parent / (arm + "-" + fusion if arm == "C0" else arm)
        model = train(c, paths, root, arm, fusion, folder)
        if arm in ("C0", "D0"):
            grouped(c, paths, root, arm, fusion, model, cuts, folder)
        for stage, paths_by_arm in files.items():
            paths_by_arm[arm] = predict(c, paths, root, model, arm, fusion, stage, folder)
        del model
    report = dict(seed=seed, synthetic=c.synthetic, cuts=cuts, fusion=fusion)
    for stage, items in files.items():
        report[stage] = analyze(c, items, cuts, seed)
    write(root.parent / "report.json", report)
    return report


def reanalyze(c: Settings, seed: int) -> dict:
    """Rebuild statistics from sealed per-row predictions, with no training."""
    dest = c.root / str(seed)
    existing = read(dest / "report.json")
    result = {k: existing[k] for k in ("seed", "synthetic", "cuts", "fusion")}
    for stage in ("test", "random"):
        files = {}
        for arm in existing[stage]["metrics"]:
            folder = arm + "-" + existing["fusion"] if arm == "C0" else arm
            path = dest / folder / (stage + ".parquet")
            if not path.exists():
                raise FileNotFoundError(path)
            files[arm] = path
        result[stage] = analyze(c, files, existing["cuts"], seed)
    write(dest / "reanalyzed.json", result)
    return result


def suite(c: Settings, paths: list[Path]) -> None:
    results = {}
    for seed in c.seeds:
        r = experiment(c, paths, seed)
        results[seed] = dict(
            fusion=r["fusion"],
            effects={
                k: {name: item["value"] for name, item in v.items()}
                for k, v in r["test"]["effects"].items()
            },
        )
        write(c.root / "seeds.json", results)
