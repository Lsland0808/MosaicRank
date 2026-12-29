"""Common-feature adaptations. Sequence order is base order, never logged position."""

import torch
from torch import nn
from torch.nn import functional as F

A = ["MLP", "MT", "Attention", "DLCM", "PRM-BASE", "SetRank", "SMAR"]
B = ["Pool", "PRM", "MIR", "B1", "B4"]
SUPPORT = ["User", "Text", "Vision"]
ORDERED = {"DLCM", "PRM-BASE", "PRM"}


def encoder(dim):
    return nn.Sequential(
        nn.Linear(dim, 128), nn.ReLU(), nn.Dropout(0.1), nn.Linear(128, 64)
    )


def attention():
    return nn.MultiheadAttention(64, 4, batch_first=True)


class Ranker(nn.Module):
    def __init__(self, width, name):
        super().__init__()
        self.name = name
        self.text = encoder(768)
        self.image = encoder(3584)
        self.context = encoder(width)
        self.head = nn.Linear(64, 1)
        self.aux = nn.Linear(64, 2)
        if name in ["Attention", "PRM-BASE", "PRM", "SetRank"]:
            self.transformer = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(64, 4, 128, 0.1, batch_first=True),
                2,
                enable_nested_tensor=False,
            )
        if name in ["PRM", "PRM-BASE"]:
            self.pos = nn.Embedding(1024, 64)
        if name == "DLCM":
            self.rnn = nn.GRU(64, 64, batch_first=True)
            self.match = nn.Linear(128, 64)
        if name in B + ["User", "SMAR"]:
            from personalization import Interaction

            self.interact = Interaction(name)

    def forward(self, x, text, image, valid, base, mask, hist=None):
        t = self.text(text.float())
        v = self.image(image.float()) * valid[..., None]
        name = self.name
        if name in ("Text", "Vision"):
            h = t if name == "Text" else v
            return self.head(h).squeeze(-1), self.aux(h)
        h = self.context(x) + t + v
        if name in B + ["User", "SMAR"]:
            h = self.interact(self, h, t, v, valid, mask, hist, x, text, image)
        if name in ("PRM", "PRM-BASE"):
            h = h + self.pos(torch.arange(h.size(1), device=h.device))
        if hasattr(self, "transformer"):
            mixed = self.transformer(h, src_key_padding_mask=mask)
            h = mixed + h if name == "SetRank" else mixed
        if name == "DLCM":
            lengths = (~mask).sum(1)
            rev = (
                lengths[:, None] - 1 - torch.arange(h.size(1), device=h.device)
            ).clamp_min(0)
            index = rev[..., None].expand_as(h)
            states, _ = self.rnn(h.gather(1, index))
            context = states[torch.arange(len(h), device=h.device), lengths - 1][
                :, None, :
            ].expand_as(h)
            h = h + torch.tanh(
                self.match(torch.cat([states.gather(1, index), context], -1))
            )
        return base + self.head(h).squeeze(-1), self.aux(h)


def batch(model, d, ids, permute=None):
    x, v, valid, t, m = d.batch(ids, True)
    ix = d.starts[ids, None] + torch.arange(m.shape[1]).numpy()
    ix = torch.as_tensor(ix.clip(max=len(d.df) - 1), device=x.device)
    hist = None
    if model.name in B + ["User"]:
        hist = (d.ht[ids], d.visual[d.hr[ids]], d.hm[ids], d.hv[ids], d.age[ids])
    args = [x, d.text[ix], v, valid, t[..., 0]]
    if permute is not None:
        row = torch.arange(len(ids), device=x.device)[:, None]
        args = [a[row, permute] for a in args]
    z, a = model(*args, m, hist)
    if permute is not None:
        z = z.gather(1, permute.argsort(1))
    return z, a, t, m, valid, d.teachers[ix]
