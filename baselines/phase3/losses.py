import torch
from torch.nn import functional as F
from models.mlp import listnet


def pairloss(z, y, m, weighted):
    pairs = (y[:, :, None] > y[:, None, :]) & ~m[:, :, None] & ~m[:, None, :]
    weight = pairs.float()
    if weighted:
        with torch.no_grad():
            rank = (
                z.masked_fill(m, -torch.inf)
                .argsort(descending=True, stable=True)
                .argsort()
                + 1
            )
            disc = (rank <= 10) / torch.log2(rank.float() + 1)
            ideal = y.masked_fill(m, 0).sort(descending=True).values
            i = torch.arange(1, z.size(1) + 1, device=z.device)
            idcg = (ideal * ((i <= 10) / torch.log2(i + 1.0))).sum(1).clamp_min(1)
            weight = (
                weight
                * (disc[:, :, None] - disc[:, None, :]).abs()
                / idcg[:, None, None]
            )
    return (
        (F.softplus(z[:, None, :] - z[:, :, None]) * weight).sum((1, 2))
        / pairs.sum((1, 2)).clamp_min(1)
    ).mean()


def loss(name, z, a, t, m):
    y = t[..., 1]
    if name in ("S-D1", "S-D2", "S-D3", "S-D4", "S-D5", "S-D6"):
        b = (
            F.binary_cross_entropy_with_logits(z, y, reduction="none")
            .masked_fill(m, 0)
            .sum(1)
            / (~m).sum(1).clamp_min(1)
        ).mean()
        if name == "S-D1":
            l = b
        elif name == "S-D4":
            l = (b + listnet(z, y, m)) / 2
        else:
            pair = pairloss(z, y, m, name != "S-D2")
            l = pair if name == "S-D5" else (b + pair) / 2
    else:
        l = listnet(z.masked_fill(m, -1e9), y, m)
    for i, k in enumerate([2, 4 if name.startswith("S") else 3]):
        if (
            name in ("R-A1", "S-D6")
            or (i == 0 and name == "R-A5")
            or (i == 1 and name == "R-A4")
        ):
            continue
        valid = ~m & torch.isfinite(t[..., k])
        if valid.any():
            p = a[..., i][valid]
            target = t[..., k][valid]
            l = l + 0.1 * (
                F.binary_cross_entropy_with_logits(p, target)
                if i == 0
                else F.smooth_l1_loss(p.sigmoid(), target)
            )
    return l
