"""Offline load harness. No network, raw ingestion or model updates on evaluation rows."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np
import psutil
import torch

from .config import Settings, read, write
from .features import DAY, RAND, Shard
from .gradients import backward
from .models import Ranker, batch, losses
from .retrieval import Index, cache_path, frozen, pair_features, select
from .training import restore, stream, sync


def describe(ms: list[float]) -> dict:
    return dict(zip(("p50", "p95", "p99"), np.percentile(ms, [50, 95, 99]).tolist()))


def benchmark(c: Settings, paths: list, args) -> dict:
    if min(args.batch, args.concurrency, args.iterations) < 1 or args.warmup < 0:
        raise ValueError("benchmark sizes")
    arm = {"C": "C0", "D": "D0"}.get(args.arm, args.arm)
    exp = c.root / str(c.seeds[0])
    root = exp / "scores"
    fusion = (
        read(exp / "validation.json")["winner"]
        if (exp / "validation.json").exists()
        else c.fusions[0]
    )
    folder = exp / (arm + "-" + fusion if arm == "C0" else arm)
    model = Ranker(c, arm == "Single").to(c.device)
    restore(model, folder / "last.pt", c)
    model.eval()
    scorers = frozen(root / str(c.days[2]), c)
    for path in paths:
        dest = cache_path(root, c.days[2], path)
        if not (dest / "ready.json").exists():
            continue
        s = Shard.open(path)
        rows, ids, scores = [
            np.load(dest / (name + ".npy"), mmap_mode="r") for name in ("rows", "ids", "scores")
        ]
        loc = np.flatnonzero((s.x[rows, DAY] >= c.days[3]) & (s.x[rows, RAND] == 0))
        if len(loc):
            break
    else:
        raise ValueError("No test requests")
    idx = Index(s)
    proc = psutil.Process()
    cuda = c.device.startswith("cuda")
    if cuda:
        torch.cuda.reset_peak_memory_stats(c.device)
    dual = arm.startswith(("C", "D")) or arm == "Swap"

    @torch.inference_mode()
    def request(i):
        times = {}
        t0 = t = perf_counter()

        def lap(name):
            nonlocal t
            sync(c)
            now = perf_counter()
            times[name] = (now - t) * 1000
            t = now

        take = loc[(np.arange(args.batch) + i * args.batch) % len(loc)]
        q = rows[take]
        if args.cached:
            pool, values = ids[take], scores[take]
            lap("cache")
        else:
            pool = idx.candidates(q, c)
            if arm != "B":
                pool = pool[:, : c.pool]
            lap("gsu")
            features, mask = pair_features(s, q, pool, c)
            first = scorers[0](features, mask)[0]
            second = scorers[1](features, mask)[0] if dual else first
            values = torch.stack([first, second], -1).cpu().numpy()
            lap("scorers")
        history, meta = select(pool, values, c, arm, fusion)
        b = batch(s, q, history, c)
        lap("select_and_gather")
        common, query = model.encoder(b)
        lap("encoder_din")
        tasks = model.interests(b, common, query)
        lap("esu")
        logits, _ = model.predict(tasks, common)
        lap("ple_towers")
        times["model"] = sum(times[k] for k in ("encoder_din", "esu", "ple_towers"))
        logits.cpu()
        lap("return")
        times["end_to_end"] = (t - t0) * 1000
        return dict(
            ms=times, events=q.tolist(), pool=meta["pool"].tolist(), rss=proc.memory_info().rss
        )

    with ThreadPoolExecutor(max_workers=args.concurrency) as workers:
        list(workers.map(request, range(args.warmup)))
        start = perf_counter()
        samples = list(workers.map(request, range(args.iterations)))
        elapsed = perf_counter() - start
    inference_gpu = torch.cuda.max_memory_allocated(c.device) if cuda else 0
    if cuda:
        torch.cuda.reset_peak_memory_stats(c.device)
    # Use only training labels, and never persist benchmark updates.
    train_batch = next(stream(c, paths, root, arm, fusion, "train"))[0]
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=c.lr)
    steps = []
    for i in range(args.warmup + args.iterations):
        sync(c)
        start = perf_counter()
        opt.zero_grad(set_to_none=True)
        logits, _ = model(train_batch)
        ls = losses(logits, train_batch["labels"], c, arm in ("Matched", "Single"))
        backward(ls, model.blocks(), arm in ("C1", "D1"), False)
        opt.step()
        sync(c)
        if i >= args.warmup:
            steps.append(1000 * (perf_counter() - start))
    info = proc.memory_info()
    if hasattr(info, "peak_wset"):
        peak = info.peak_wset
    else:
        import resource
        import sys

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
            1 if sys.platform == "darwin" else 1024
        )
    result = dict(
        arm=arm,
        device=c.device,
        shard=path.name,
        cache=args.cached,
        warmup=args.warmup,
        batch=args.batch,
        concurrency=args.concurrency,
        iterations=args.iterations,
        per_batch_ms={k: describe([v["ms"][k] for v in samples]) for k in samples[0]["ms"]},
        throughput=args.iterations * args.batch / elapsed,
        peak_process_bytes=peak,
        inference_gpu_bytes=inference_gpu,
        train_gpu_bytes=torch.cuda.max_memory_allocated(c.device) if cuda else 0,
        train_batch=len(train_batch["labels"]),
        train_ms=describe(steps),
        train_samples=steps,
        samples=samples,
    )
    write(
        exp
        / f"benchmark-{arm}-{'cached' if args.cached else 'live'}-{args.batch}x{args.concurrency}.json",
        result,
    )
    return result
