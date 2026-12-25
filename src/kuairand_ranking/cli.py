"""Command line entry point. Run from a repository checkout."""

import argparse
from dataclasses import replace
from pathlib import Path

import torch

from .config import ARMS, load
from .data import prepare
from .experiments import suite
from .retrieval import pretrain
from .synthetic import generate


def main():
    p = argparse.ArgumentParser(prog="kr")
    p.add_argument(
        "command", choices=["demo", "prepare", "pretrain", "run", "benchmark", "audit", "analyze"]
    )
    p.add_argument("-c", "--config", action="append", default=[])
    p.add_argument("--work")
    p.add_argument("--device")
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--iterations", type=int, default=50)
    p.add_argument("--concurrency", type=int, default=1)
    p.add_argument("--arm", choices=sorted(ARMS), default="D1")
    p.add_argument("--cached", action="store_true")
    a = p.parse_args()
    c = load(*((["configs/experiments/demo.toml"] if a.command == "demo" else []) + a.config))
    if a.work:
        c = replace(c, work=a.work)
    if a.device:
        c = replace(c, device=a.device)
    torch.set_num_threads(c.threads)
    if a.command == "demo":
        if not c.synthetic:
            raise ValueError("Demo requires a synthetic configuration")
        if not Path(c.raw).exists():
            generate(Path(c.raw))
    paths = prepare(c)
    if a.command == "pretrain":
        for seed in c.seeds:
            pretrain(c, paths, seed)
    elif a.command in ("run", "demo"):
        suite(c, paths)
    elif a.command == "audit":
        from .audit import export

        for seed in c.seeds:
            export(c, paths, a.arm, seed)
    elif a.command == "analyze":
        from .experiments import reanalyze

        for seed in c.seeds:
            reanalyze(c, seed)
    elif a.command == "benchmark":
        from .benchmark import benchmark

        benchmark(c, paths, a)
    print("Run directory", c.root.resolve())


if __name__ == "__main__":
    main()
