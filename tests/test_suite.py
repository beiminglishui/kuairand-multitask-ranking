from types import SimpleNamespace

import pytest
import torch

from kuairand_ranking.benchmark import benchmark
from kuairand_ranking.config import read
from kuairand_ranking.experiments import suite
from kuairand_ranking.training import stream, train


def test_real_updates_all_arms(cfg, prepared):
    paths, root = prepared
    suite(cfg, paths)
    report = read(root.parent / "report.json")
    assert report["synthetic"] and set(report["test"]["metrics"]) == set(cfg.arms)
    assert set(report["random"]["metrics"]) == set(cfg.arms)
    assert report["test"]["low_minus_high_ap"]["valid"] > 0
    assert report["test"]["effects"]["gauc"]["interaction"]["ci95"]
    assert report["test"]["effects"]["ap"]["retrieval"]["ci95"]
    assert set(read(root.parent / "validation.json")["trials"]) == set(cfg.fusions)
    runs = [
        read(root.parent / f / "training.json")
        for f in ("C0-" + report["fusion"], "C1", "D0", "D1", "Swap")
    ]
    assert len({v["params"] for v in runs}) == 1
    assert len({str([r["ids"] for r in v["diagnostics"]]) for v in runs}) == 1
    grouped = [
        read(root.parent / f / "group_diagnostics.json") for f in ("C0-" + report["fusion"], "D0")
    ]
    assert any(g["records"] for g in grouped[0].values())
    matched = [{k: [r["ids"] for r in v["records"]] for k, v in g.items()} for g in grouped]
    assert matched[0] == matched[1]
    assert runs[1]["vjp_calls"] > runs[0]["vjp_calls"]
    assert all(v["steps"] > 0 and v["summary"]["encoder"]["valid"] for v in runs)
    for cached in [True, False]:
        args = SimpleNamespace(
            arm="D1", cached=cached, iterations=2, warmup=1, concurrency=1, batch=2
        )
        bench = benchmark(cfg, paths, args)
        assert len(bench["samples"]) == 2 and bench["throughput"] > 0
        assert ("gsu" in bench["per_batch_ms"]) != cached


def test_restart_inside_epoch(cfg, prepared, tmp_path, monkeypatch):
    from dataclasses import replace

    from kuairand_ranking import training

    c = replace(cfg, checkpoint_steps=3)
    paths, root = prepared
    reference = train(c, paths, root, "D1", "rrf", tmp_path / "ref")

    def interrupted(*args, **kwargs):
        for i, data in enumerate(stream(*args, **kwargs)):
            if i == 4:
                raise InterruptedError
            yield data

    monkeypatch.setattr(training, "stream", interrupted)
    with pytest.raises(InterruptedError):
        train(c, paths, root, "D1", "rrf", tmp_path / "resume")
    monkeypatch.setattr(training, "stream", stream)
    other = train(c, paths, root, "D1", "rrf", tmp_path / "resume")
    for a, b in zip(reference.parameters(), other.parameters()):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
