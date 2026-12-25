"""Run settings, immutable cache identity and atomic output helpers."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import subprocess
import tomllib
from dataclasses import asdict, dataclass
from datetime import date
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

ARMS = {"Single", "Matched", "A", "B", "C", "C0", "C1", "D", "D0", "D1", "Swap"}


@dataclass(frozen=True)
class Settings:
    raw: str
    work: str
    synthetic: bool
    dates: list[str]
    offset_hours: int
    delay: int
    feedback: bool
    random_history: bool
    shards: int
    memory: str
    threads: int
    tag_limit: int
    fold_days: int
    short: int
    lookback: int
    pool: int
    recent: int
    k: int
    dim: int
    heads: int
    buckets: int
    batch: int
    epochs: int
    lr: float
    weights: list[float]
    device: str
    checkpoint_steps: int
    diagnostic_batches: int
    seeds: list[int]
    bootstrap: int
    fusions: list[str]
    alpha: float
    arms: list[str]
    cache_scores: bool = True
    user_mod: int = 1

    def __post_init__(self):
        if len(self.days) != 5 or sorted(set(self.days)) != self.days:
            raise ValueError("dates")
        if (
            min(
                self.user_mod,
                self.delay,
                self.shards,
                self.short,
                self.k,
                self.pool,
                self.fold_days,
                self.batch,
                self.epochs,
                self.tag_limit,
                self.buckets,
                self.bootstrap,
                self.threads,
                self.diagnostic_batches,
                self.heads,
                self.dim,
                self.checkpoint_steps,
            )
            < 1
        ):
            raise ValueError("positive sizes required")
        if (
            self.k > 128
            or self.lookback > 10000
            or self.lookback < 1
            or not 0 <= self.recent <= self.pool
            or self.dim % self.heads
        ):
            raise ValueError("invalid retrieval or model sizes")
        if not 0 <= self.alpha <= 1 or len(self.weights) != 2 or min(self.weights) <= 0:
            raise ValueError("weights")
        if self.delay > self.days[2] - self.days[1]:
            raise ValueError("delay leaves no mature training examples")
        if not self.arms or not set(self.arms) <= ARMS:
            raise ValueError("arms")
        if not self.seeds or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("seeds")
        if not self.fusions or not set(self.fusions) <= {"rrf", "norm", "quota"}:
            raise ValueError("fusion")

    @property
    def days(self) -> list[int]:
        return [(date.fromisoformat(s) - date(1970, 1, 1)).days for s in self.dates]

    @property
    def root(self) -> Path:
        return Path(self.work)

    def folds(self) -> list[int]:
        return [*range(self.days[1], self.days[2], self.fold_days), self.days[2]]


def load(*files: str) -> Settings:
    options = {}
    for f in (
        "configs/data/27k.toml",
        "configs/model/base.toml",
        "configs/experiments/full.toml",
        *files,
    ):
        options.update(tomllib.loads(Path(f).read_text("utf8")))
    return Settings(**options)


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def write(path: Path, obj: object) -> None:
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".partial")
    tmp.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False, default=lambda x: x.item()),
        "utf8",
    )
    os.replace(tmp, path)


def read(path: Path):
    return json.loads(path.read_text("utf8"))


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def manifest(c: Settings, files: list[Path]) -> None:
    """Reject stale outputs, including changed inputs and implementation."""
    src = Path(__file__).parent
    info = dict(
        config=asdict(c),
        inputs={p.name: digest(p) for p in files},
        code={p.relative_to(src).as_posix(): digest(p) for p in sorted(src.rglob("*.py"))},
        packages={
            p: version(p) for p in ("torch", "numpy", "duckdb", "pyarrow", "scikit-learn", "psutil")
        },
        python=platform.python_version(),
        os=platform.platform(),
        device=torch.cuda.get_device_name()
        if c.device.startswith("cuda")
        else platform.processor(),
    )
    path = c.root / "manifest.json"
    if path.exists():
        prev = read(path)
        prev.pop("commit", None)
        if prev != info:
            raise ValueError("Run changed. Choose a fresh work directory.")
        return
    try:
        info["commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        info["commit"] = "unversioned"
    write(path, info)
