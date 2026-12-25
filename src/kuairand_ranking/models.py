"""DIN, two candidate-query attention branches and progressive layered extraction."""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor, nn

from .config import Settings
from .features import ROLL_DIM, L, P, Shard, T, U, item_columns, sequences


def batch(s: Shard, q: np.ndarray, hist: tuple, c: Settings) -> dict:
    """Create a feature-only mapping and isolated labels. Zero-based item ids remain valid."""

    def tensor(x):
        return torch.tensor(x, device=c.device)

    def seq(ids):
        return tuple(map(tensor, sequences(s, q, ids, c)))

    return dict(
        user=tensor(s.x[q, U]),
        scene=tensor(s.x[q, T]),
        target=tensor(item_columns(s.x[q])),
        stats=tensor(s.rolling[q]),
        short=seq(s.short_ids(q, c)),
        long=[seq(h) for h in hist],
        labels=tensor(s.x[q, L : P + 1]),
    )


class Bucket(nn.Embedding):
    """Fixed hashing, zero reserved for unknown. No vocabulary fit on future rows."""

    def forward(self, x: Tensor) -> Tensor:
        return super().forward(torch.where(x < 0, 0, x % (self.num_embeddings - 1) + 1))


class Encoder(nn.Module):
    def __init__(self, c: Settings):
        super().__init__()
        d = c.dim
        self.user, self.video, self.author, self.tag, self.scene = [
            Bucket(n + 1, d, 0) for n in (c.buckets, c.buckets, c.buckets, min(8192, c.buckets), 16)
        ]
        self.item = nn.Sequential(nn.Linear(d * 3, d), nn.LayerNorm(d))
        self.context = nn.Linear(5, d, bias=False)
        self.din = nn.Sequential(nn.Linear(4 * d + 5, d), nn.SiLU(), nn.Linear(d, 1))
        self.common = nn.Sequential(nn.Linear(4 * d + ROLL_DIM, d), nn.SiLU())

    def content(self, x: Tensor) -> Tensor:
        tags = x[..., 2:]
        pooled = self.tag(tags).sum(-2) / (tags >= 0).sum(-1, keepdim=True).clamp_min(1)
        return self.item(torch.cat([self.video(x[..., 0]), self.author(x[..., 1]), pooled], -1))

    def forward(self, b: dict):
        q = self.content(b["target"])
        items, aux, mask = b["short"]
        h = self.content(items) + self.context(aux)
        t = q.unsqueeze(1).expand_as(h)
        z = torch.cat([t, h, t - h, t * h, aux], -1)
        # Unnormalized DIN activation preserves intensity. Padding contributes exactly zero.
        short = (self.din(z) * mask.unsqueeze(-1) * h).sum(1)
        common = self.common(
            torch.cat([self.user(b["user"]), q, self.scene(b["scene"]), short, b["stats"]], -1)
        )
        return common, q


class ESU(nn.Module):
    def __init__(self, c: Settings):
        super().__init__()
        self.attn = nn.MultiheadAttention(c.dim, c.heads, batch_first=True)
        self.merge = nn.Sequential(nn.Linear(2 * c.dim + 1, c.dim), nn.SiLU())

    def attend(self, q: Tensor, h: Tensor, mask: Tensor):
        empty = ~mask.any(1)
        safe = mask.clone()
        safe[:, 0] |= empty
        pooled = self.attn(q[:, None], h, h, key_padding_mask=~safe, need_weights=False)[0][:, 0]
        return pooled.masked_fill(empty[:, None], 0), empty[:, None].float()

    def forward(self, encoder: Encoder, q: Tensor, x: Tensor, seq: tuple) -> Tensor:
        ids, aux, mask = seq
        pooled, empty = self.attend(q, encoder.content(ids) + encoder.context(aux), mask)
        return self.merge(torch.cat([x, pooled, empty], 1))


class Extraction(nn.Module):
    def __init__(self, d: int, last: bool):
        super().__init__()

        def expert():
            return nn.Sequential(nn.Linear(d, d), nn.SiLU())

        self.shared = nn.ModuleList([expert(), expert()])
        self.private = nn.ModuleList([expert(), expert()])
        self.gates = nn.ModuleList([nn.Linear(d, 3), nn.Linear(d, 3)])
        self.shared_gate = None if last else nn.Linear(d, 4)

    def forward(self, tasks: list[Tensor], common: Tensor):
        shared = [m(common) for m in self.shared]
        private = [m(x) for m, x in zip(self.private, tasks)]
        gates = [m(x).softmax(-1) for m, x in zip(self.gates, tasks)]

        def mix(w, x):
            return (w.unsqueeze(2) * torch.stack(x, 1)).sum(1)

        out = [mix(w, [p, *shared]) for p, w in zip(private, gates)]
        if self.shared_gate is not None:
            gates.append(self.shared_gate(common).softmax(-1))
            common = mix(gates[-1], [*private, *shared])
        return out, common, gates


class Ranker(nn.Module):
    def __init__(self, c: Settings, single: bool = False):
        super().__init__()
        self.encoder = Encoder(c)
        self.single = single
        d = c.dim
        self.esu = nn.ModuleList(ESU(c) for _ in range(1 if single else 2))
        self.layers = nn.ModuleList([] if single else [Extraction(d, False), Extraction(d, True)])
        self.towers = nn.ModuleList(
            nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, 1)) for _ in self.esu
        )

    def interests(self, b: dict, x: Tensor, q: Tensor):
        return [m(self.encoder, q, x, h) for m, h in zip(self.esu, b["long"])]

    def predict(self, tasks: list[Tensor], common: Tensor):
        gates = []
        for layer in self.layers:
            tasks, common, weights = layer(tasks, common)
            gates.extend(weights)
        return torch.cat([m(x) for m, x in zip(self.towers, tasks)], -1), gates

    def forward(self, b: dict):
        common, q = self.encoder(b)
        return self.predict(self.interests(b, common, q), common)

    def blocks(self) -> dict[str, list[nn.Parameter]]:
        result = {"encoder": list(self.encoder.parameters())}
        for i, layer in enumerate(self.layers, 1):
            result[f"experts{i}"] = list(layer.shared.parameters())
            if layer.shared_gate is not None:
                result[f"shared_gate{i}"] = list(layer.shared_gate.parameters())
        return result


def losses(logits: Tensor, y: Tensor, c: Settings, view_only: bool = False) -> list[Tensor | None]:
    result = []
    for i, w in enumerate(c.weights):
        valid = y[:, i] >= 0
        if (view_only and i) or not valid.any():
            result.append(None)
        else:
            result.append(
                w
                * nn.functional.binary_cross_entropy_with_logits(
                    logits[valid, i], y[valid, i].float()
                )
            )
    return result
