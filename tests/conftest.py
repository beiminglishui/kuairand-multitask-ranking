from dataclasses import replace

import pytest
import torch

from kuairand_ranking.config import load
from kuairand_ranking.data import prepare
from kuairand_ranking.retrieval import pretrain
from kuairand_ranking.synthetic import generate

torch.set_num_threads(1)


@pytest.fixture(scope="session")
def cfg(tmp_path_factory):
    d = tmp_path_factory.mktemp("kr")
    c = replace(load("configs/experiments/demo.toml"), work=str(d / "run"), raw=str(d / "inputs"))
    generate(d / "inputs")
    return c


@pytest.fixture(scope="session")
def prepared(cfg):
    paths = prepare(cfg)
    return paths, pretrain(cfg, paths, cfg.seeds[0])
