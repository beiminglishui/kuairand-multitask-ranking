"""Two-task symmetric PCGrad. FP32 task losses are already normalized and weighted."""

from __future__ import annotations

import math
from collections import defaultdict

import torch
from torch import Tensor
from torch.nn import Parameter


def dot(a: list, b: list, zero: Tensor) -> Tensor:
    return sum(
        (torch.sum(x * y) for x, y in zip(a, b) if x is not None and y is not None),
        zero,
    )


def project(a: list, b: list) -> list:
    """Simultaneous projection against ORIGINAL vectors, with unused entries treated as zero."""
    if not any(x is not None for x in a + b):
        return [None] * len(a)
    zero = next(t for t in a + b if t is not None).new_zeros(())
    ab = dot(a, b, zero).clamp_max(0)
    aa, bb = dot(a, a, zero), dot(b, b, zero)

    def scale(z):
        return 1 - ab / torch.where(z > 0, z, torch.ones_like(z))

    left, right = scale(aa), scale(bb)
    return [
        None
        if x is None and y is None
        else (x * left if x is not None else 0) + (y * right if y is not None else 0)
        for x, y in zip(a, b)
    ]


def diagnostic(a: list, b: list) -> dict:
    if not any(g is not None for g in a + b):
        x = y = z = 0.0
    else:
        zero = next(t for t in a + b if t is not None).new_zeros(())
        x, y, z = map(float, torch.stack([dot(a, a, zero), dot(b, b, zero), dot(a, b, zero)]))
    x, y = math.sqrt(x), math.sqrt(y)
    return dict(view=x, like=y, ratio=x / y if y else None, cos=z / (x * y) if x * y else None)


def backward(
    loss: list[Tensor | None], blocks: dict[str, list[Parameter]], pc: bool, record: bool
) -> dict:
    """Normal backward preserves cross-task graph paths in all private parameters."""
    active = [v for v in loss if v is not None]
    params = [p for block in blocks.values() for p in block]
    stats = {}
    both = len(active) == 2
    if record or (pc and both):
        a, b = [
            list(torch.autograd.grad(v, params, allow_unused=True, retain_graph=True))
            if v is not None
            else [None] * len(params)
            for v in loss
        ]
        if record:
            start = 0
            for name, block in blocks.items():
                end = start + len(block)
                stats[name] = diagnostic(a[start:end], b[start:end])
                start = end
    if active:
        sum(active).backward()
    if pc and both:
        for p, g in zip(params, project(a, b)):
            p.grad = g
    return stats


def gate_stats(gates: list[Tensor]) -> list:
    return [
        dict(
            mean=g.detach().mean(0).tolist(),
            std=g.detach().std(0, unbiased=False).tolist(),
            entropy=float(-(g.detach() * g.detach().clamp_min(1e-12).log()).sum(1).mean()),
        )
        for g in gates
    ]


def summarize(rows: list[dict]) -> dict:
    groups = defaultdict(list)
    for row in rows:
        for k, v in row["blocks"].items():
            groups[k].append(v)
    result = {}
    for name, records in groups.items():
        cos = [v["cos"] for v in records if v["cos"] is not None]
        result[name] = dict(
            total=len(records),
            valid=len(cos),
            zero_rate=1 - len(cos) / len(records),
            negative_rate=sum(x < 0 for x in cos) / len(cos) if cos else None,
            mean_cos=sum(cos) / len(cos) if cos else None,
        )
    return result
