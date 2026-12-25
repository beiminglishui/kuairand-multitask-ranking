import numpy as np
import pytest
import torch

from kuairand_ranking.features import Shard
from kuairand_ranking.gradients import backward, project, summarize
from kuairand_ranking.models import Ranker, batch, losses
from kuairand_ranking.retrieval import save_state
from kuairand_ranking.training import restore, stream


def test_symmetric_projection_and_private():
    p = torch.nn.Parameter(torch.ones(2))
    t = torch.nn.Parameter(torch.ones(1))
    extra = torch.nn.Parameter(torch.zeros(2))
    stats = backward([p[0] + 2 * t, -p[0] + p[1] + 3 * t], {"e": [p, extra]}, True, True)
    torch.testing.assert_close(p.grad, torch.tensor([0.5, 1.5]))
    assert extra.grad is None and t.grad.item() == 5
    assert stats["e"]["cos"] == pytest.approx(-1 / np.sqrt(2))
    assert torch.equal(project([torch.zeros(1)], [t.detach()])[0], t.detach())
    assert project([None], [None]) == [None]
    assert project([t.detach()], [None])[0].item() == 1


def test_missing_and_denominator(cfg):
    p = torch.nn.Parameter(torch.tensor([[0.0, 0.0], [0.0, 0.0]]))
    ls = losses(p, torch.tensor([[1, -1], [0, -1]]), cfg)
    stat = backward(ls, {"e": [p]}, True, True)
    torch.testing.assert_close(p.grad, torch.tensor([[-0.25, 0.0], [0.25, 0.0]]))
    assert stat["e"]["cos"] is None
    assert backward([None, None], {"e": [p]}, True, True)["e"]["view"] == 0
    records = [dict(blocks=stat), dict(blocks={"e": {"cos": -0.1}})]
    assert summarize(records)["e"]["negative_rate"] == 1


def test_empty_and_full_mask(cfg, prepared):
    paths, _ = prepared
    s = Shard.open(paths[0])
    empty = np.full((1, cfg.k), -1)
    b = batch(s, np.array([0]), (empty, empty), cfg)
    m = Ranker(cfg)
    q = torch.randn(1, cfg.dim)
    v, flag = m.esu[0].attend(q, q[:, None], torch.zeros(1, 1, dtype=torch.bool))
    assert flag.item() and not v.any()
    pred, g = m(b)
    assert torch.isfinite(pred).all()
    pred.sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)


def test_model_updates_and_checkpoint(cfg, prepared, tmp_path):
    paths, root = prepared
    b = next(stream(cfg, paths, root, "D0", "rrf", "train"))[0]
    m = Ranker(cfg)
    opt = torch.optim.Adam(m.parameters())
    prev = [
        p.detach().clone()
        for p in (
            m.encoder.din[0].weight,
            m.esu[1].attn.in_proj_weight,
            m.layers[1].shared[0][0].weight,
        )
    ]
    pred, gates = m(b)
    assert [g.shape[1] for g in gates] == [3, 3, 4, 3, 3]
    backward(losses(pred, b["labels"], cfg), m.blocks(), True, True)
    opt.step()
    for before, after in zip(
        prev,
        (m.encoder.din[0].weight, m.esu[1].attn.in_proj_weight, m.layers[1].shared[0][0].weight),
    ):
        assert not torch.equal(before, after)
    path = tmp_path / "state.pt"
    save_state(path, dict(model=m.state_dict(), optimizer=opt.state_dict(), offset=1))
    copy = Ranker(cfg)
    optimizer = torch.optim.Adam(copy.parameters())
    assert restore(copy, path, cfg, optimizer)["offset"] == 1
    torch.testing.assert_close(copy(b)[0], m(b)[0])
    assert len(optimizer.state) == len(opt.state)
