"""Streaming minibatches over a single frozen candidate cache per seed."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from .config import Settings, read, seed_all, write
from .features import DAY, MS, RAND, L, P, Shard, U
from .gradients import backward, gate_stats, summarize
from .models import Ranker, batch, losses
from .retrieval import cache_path, cached, chunks, save_state, select


def sync(c: Settings):
    if c.device.startswith("cuda"):
        torch.cuda.synchronize(c.device)


def stream(
    c: Settings,
    paths: list[Path],
    root: Path,
    arm: str,
    fusion: str,
    stage: str,
    epoch: int = 0,
    skip: int = 0,
):
    """Reconstruct the same order after a checkpoint, without replaying prior model steps."""
    train = stage == "train"
    rng = np.random.default_rng(int(root.parent.name) + epoch)
    folders = [(f, p) for f in (c.folds()[:-1] if train else [c.days[2]]) for p in paths]
    if train:
        rng.shuffle(folders)
    for start, path in folders:
        dest = cache_path(root, start, path)
        if not (dest / "ready.json").exists():
            continue
        s = Shard.open(path)
        rows, ids, scores = cached(c, dest, s)
        if train:
            eligible = np.flatnonzero(s.x[rows, DAY] < c.days[2] - c.delay + 1)
            ix = rng.permutation(eligible)
        elif stage == "val":
            ix = np.flatnonzero(s.x[rows, DAY] < c.days[3])
        else:
            ix = np.flatnonzero(
                (s.x[rows, DAY] >= c.days[3]) & (s.x[rows, RAND] == int(stage == "random"))
            )
        for loc in chunks(ix, c.batch):
            if skip:
                skip -= 1
                continue
            q = rows[loc]
            hist, meta = select(ids[loc], scores[loc], c, arm, fusion)
            yield batch(s, q, hist, c), meta, s.x[q], q, int(path.name.split("=")[1])


def restore(model: Ranker, path: Path, c: Settings, opt=None) -> dict:
    data = torch.load(path, map_location=c.device, weights_only=True)
    model.load_state_dict(data.pop("model"))
    state = data.pop("optimizer")
    if opt is not None:
        opt.load_state_dict(state)
    return data


def train(c: Settings, paths: list[Path], root: Path, arm: str, fusion: str, dest: Path) -> Ranker:
    seed_all(int(root.parent.name))
    model = Ranker(c, arm == "Single").to(c.device)
    opt = torch.optim.Adam(model.parameters(), lr=c.lr)
    checkpoint = dest / "last.pt"
    state = dict(
        epoch=0,
        offset=0,
        steps=0,
        diagnostics=[],
        seconds=0.0,
        backward_seconds=0.0,
        vjp_calls=0,
        peak_gpu=0,
        valid=[0, 0],
        positive=[0, 0],
        loss_sum=0.0,
    )
    if checkpoint.exists():
        state = restore(model, checkpoint, c, opt)
    if c.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(c.device)

    # Buffer step statistics to the same checkpoint boundary as the optimizer.
    samples = []

    def save():
        if samples:
            folder = dest / "batches"
            folder.mkdir(parents=True, exist_ok=True)
            tmp = folder / "writing.partial"
            pq.write_table(pa.Table.from_pylist(samples), tmp, compression="zstd")
            tmp.replace(folder / f"{state['steps']:010d}.parquet")
            samples.clear()
        if c.device.startswith("cuda"):
            state["peak_gpu"] = max(state["peak_gpu"], torch.cuda.max_memory_allocated(c.device))
        save_state(checkpoint, dict(model=model.state_dict(), optimizer=opt.state_dict(), **state))

    pc = arm in ("C1", "D1")
    blocks = model.blocks()
    for epoch in range(state["epoch"], c.epochs):
        model.train()
        start = perf_counter()
        for b, _meta, x, q, part in stream(
            c, paths, root, arm, fusion, "train", epoch, state["offset"]
        ):
            opt.zero_grad(set_to_none=True)
            logits, gates = model(b)
            loss = losses(logits, b["labels"], c, arm in ("Single", "Matched"))
            record = state["offset"] < c.diagnostic_batches
            sync(c)
            t = perf_counter()
            stats = backward(loss, blocks, pc, record)
            sync(c)
            state["backward_seconds"] += perf_counter() - t
            active = [a for a in loss if a is not None]
            if record or (pc and len(active) == 2):
                state["vjp_calls"] += len(active)
            if active:
                opt.step()
                state["loss_sum"] += float(sum(active).detach())
            y = x[:, L : P + 1]
            valid = (y >= 0).sum(0).tolist()
            pos = (y == 1).sum(0).tolist()
            for task in range(2):
                state["valid"][task] += valid[task]
                state["positive"][task] += pos[task]
            samples.append(
                dict(
                    step=state["steps"],
                    epoch=epoch,
                    shard=part,
                    view_valid=valid[0],
                    like_valid=valid[1],
                    view_pos=pos[0],
                    like_pos=pos[1],
                    loss=float(sum(active).detach()) if active else 0.0,
                )
            )
            if record:
                state["diagnostics"].append(
                    dict(
                        epoch=epoch,
                        step=state["steps"],
                        shard=part,
                        ids=q.tolist(),
                        valid=valid,
                        positive=pos,
                        blocks=stats,
                        gates=gate_stats(gates),
                    )
                )
            state["steps"] += 1
            state["offset"] += 1
            if state["steps"] % c.checkpoint_steps == 0:
                state["seconds"] += perf_counter() - start
                save()
                start = perf_counter()
        if not state["steps"]:
            raise ValueError("No mature training labels in configured window")
        state.update(epoch=epoch + 1, offset=0, seconds=state["seconds"] + perf_counter() - start)
        save()
        print(arm, fusion, epoch + 1, state["steps"], flush=True)
    write(
        dest / "training.json",
        dict(
            **state,
            arm=arm,
            fusion=fusion,
            params=sum(p.numel() for p in model.parameters()),
            summary=summarize(state["diagnostics"]),
        ),
    )
    return model.eval()


@torch.inference_mode()
def predict(
    c: Settings,
    paths: list[Path],
    root: Path,
    model: Ranker,
    arm: str,
    fusion: str,
    stage: str,
    dest: Path,
) -> Path:
    path = dest / (stage + ".parquet")
    if path.exists():
        return path
    writer = None
    buffer = []
    buffered = 0
    tmp = path.with_suffix(".partial")
    try:
        for b, meta, x, q, part in stream(c, paths, root, arm, fusion, stage):
            pred = model(b)[0].cpu().numpy()
            row = dict(
                shard=np.full(len(x), part, np.int32),
                event=q,
                user=x[:, U],
                ms=x[:, MS],
                view=x[:, L].astype("int8"),
                like=x[:, P].astype("int8"),
                p=pred[:, 0],
                **meta,
            )
            if arm not in ("Single", "Matched"):
                row["r"] = pred[:, 1]
            for key in ("pool", "scored", "unique", "base"):
                row[key] = row[key].astype("int32")
            table = pa.table(row)
            if writer is None:
                writer = pq.ParquetWriter(tmp, table.schema, compression="zstd")
            buffer.append(table)
            buffered += len(table)
            if buffered >= 65536:
                writer.write_table(pa.concat_tables(buffer))
                buffer.clear()
                buffered = 0
        if buffer:
            writer.write_table(pa.concat_tables(buffer))
    finally:
        if writer is not None:
            writer.close()
    if writer is not None:
        tmp.replace(path)
    return path


def thresholds(c: Settings, paths: list[Path], root: Path) -> list:
    """Exact empirical tertiles from training full-pool requests only, via a discrete histogram."""
    dest = root.parent / "thresholds.json"
    if dest.exists():
        return read(dest)["cuts"]
    hist = Counter()
    counts = Counter()
    for start in c.folds()[:-1]:
        for path in paths:
            d = cache_path(root, start, path)
            if not (d / "ready.json").exists():
                continue
            s = Shard.open(path)
            rows, ids, values = cached(c, d, s)
            eligible = np.flatnonzero(s.x[rows, DAY] < c.days[2] - c.delay + 1)
            for loc in chunks(eligible, c.batch):
                _, m = select(ids[loc], values[loc], c, "D0")
                hist.update(m["jac"][~m["shortfall"]].tolist())
                counts.update(
                    dict(rows=len(loc), short=int(m["shortfall"].sum()), base=int(m["base"].sum()))
                )
    values = sorted(hist)
    cuts = (
        [
            values[np.searchsorted(np.cumsum([hist[v] for v in values]), sum(hist.values()) * q)]
            for q in (1 / 3, 2 / 3)
        ]
        if hist
        else [0.0, 1.0]
    )
    write(dest, dict(cuts=cuts, full=sum(hist.values()), **counts))
    return cuts
