import torch
from torch import nn
from data import Dataset
from multitask import Rank


class Model(Rank):
    def __init__(self, width, name):
        super().__init__(width + int(name == "S-C5"), True, "MT")
        self.name = name
        self.hist = name.startswith("R-B")
        if self.hist and name != "R-B1":
            self.attn = nn.MultiheadAttention(64, 4, batch_first=True)
        if name == "R-B4":
            self.gate = nn.Linear(128, 1)

    def interest(self, h, v, ok):
        k = self.project(v.float()) * ok.unsqueeze(-1)
        mask = ~ok.clone()
        empty = ~ok.any(1)
        mask[empty, 0] = False
        if self.name in ("R-B1", "R-B2"):
            if self.name == "R-B2":
                k = self.attn(k, k, k, key_padding_mask=mask, need_weights=False)[0]
            u = (k * ok.unsqueeze(-1)).sum(1) / ok.sum(1, keepdim=True).clamp_min(1)
            u = u[:, None, :].expand_as(h)
        else:
            u = self.attn(h, k, k, key_padding_mask=mask, need_weights=False)[0]
        if self.name == "R-B4":
            u = u * self.gate(torch.cat([h, u], -1)).sigmoid()
        return u.masked_fill(empty[:, None, None], 0)

    def forward(self, x, v, valid, base, history=None):
        h = self.encoder(x)
        r = self.project(v.float()) * valid.unsqueeze(-1)
        if self.hist:
            h = h + self.interest(h + r, *history)
        z = base + self.head[0](h).squeeze(-1) + self.residual(r).squeeze(-1)
        return z, self.aux(h + r)


def batch(model, d, ids):
    x, v, valid, t, m = d.batch(ids, True)
    base = t[..., 0]
    if model.name in ("S-C5", "S-C6"):
        ix = d.starts[ids, None] + torch.arange(x.shape[1]).numpy()
        tree = d.tree[
            torch.as_tensor(ix.clip(max=len(d.tree) - 1), device=x.device)
        ].masked_fill(m, 0)
        if model.name == "S-C5":
            x = torch.cat([x, tree.unsqueeze(-1)], -1)
        else:
            base = tree
    hist = (d.visual[d.hrows[ids]], d.hvalid[ids]) if model.hist else None
    z, a = model(x, v, valid, base, hist)
    return z, a, t, m
