import torch
from torch import nn
from torch.nn import functional as F
from rankers import attention
from models.mlp import listnet


class Interaction(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.name = name
        if name == "SMAR":
            self.tv = attention()
            self.vt = attention()
            self.hybrid = nn.Linear(128, 64)
        if name == "B4":
            self.cross = attention()
            self.gate = nn.Linear(128, 1)
        if name == "MIR":
            self.page = attention()
            self.sequence = nn.GRU(64, 64, batch_first=True)
            self.decay = nn.Linear(64, 1)
            self.combine = nn.Linear(192, 64, bias=False)
        if name == "PRM":
            self.inject = nn.Linear(64, 64, bias=False)
        if name == "User":
            self.user = nn.Linear(128, 64, bias=False)

    def forward(self, net, h, t, v, valid, mask, hist, x, rawtext, rawimg):
        if self.name == "SMAR":
            ok = valid & ~mask
            safe = ok.clone()
            safe[:, 0] |= ~ok.any(1)
            left = (
                self.tv(t, v, v, key_padding_mask=~safe, need_weights=False)[0]
                * ok.any(1)[:, None, None]
            )
            right = (
                self.vt(v, t, t, key_padding_mask=mask, need_weights=False)[0]
                * ok[..., None]
            )
            return h + self.hybrid(torch.cat([left, right], -1))
        text, img, hm, hv, age = hist
        if self.name == "PRM":
            with torch.no_grad():
                u = self.pretrained
                u.eval()
                query = (
                    u.context(x)
                    + u.text(rawtext.float())
                    + u.image(rawimg.float()) * valid[..., None]
                )
                history = u.text(text.float()) + u.image(img.float()) * hv[..., None]
                avg = (history * hm[..., None]).sum(1, keepdim=True) / hm.sum(1)[
                    :, None, None
                ].clamp_min(1)
                personalized = u.interact.user(
                    torch.cat([avg.expand_as(h), avg * query], -1)
                )
            return h + self.inject(personalized)
        visual = net.image(img.float()) * hv[..., None]
        only_image = self.name in ("B1", "B4")
        ok = hv if only_image else hm
        history = visual if only_image else net.text(text.float()) + visual
        avg = (history * ok[..., None]).sum(1, keepdim=True) / ok.sum(1)[
            :, None, None
        ].clamp_min(1)
        if self.name == "User":
            return h + self.user(torch.cat([avg.expand_as(h), avg * h], -1))
        if self.name == "B4":
            safe = ok.clone()
            safe[:, 0] |= ~ok.any(1)
            r = self.cross(
                h, history, history, key_padding_mask=~safe, need_weights=False
            )[0]
            return (
                h
                + r
                * self.gate(torch.cat([h, r], -1)).sigmoid()
                * ok.any(1)[:, None, None]
            )
        if self.name == "MIR":
            page = self.page(h, h, h, key_padding_mask=mask, need_weights=False)[0]
            seq = self.sequence(history)[0]
            similarity = (page @ seq.transpose(1, 2)) / 8
            similarity = similarity - F.softplus(self.decay(avg)) * age[:, None, :]
            weights = (
                similarity.masked_fill(~hm[:, None, :], -1e9).softmax(-1)
                * hm[:, None, :]
            )
            context = (
                similarity.masked_fill(mask[..., None], -1e9).softmax(1).transpose(1, 2)
                @ page
            )
            return h + self.combine(
                torch.cat([page, weights @ seq, weights @ context], -1)
            )
        return h + avg


def mle(z, teacher, mask):
    # Pairwise order is supplied by the frozen teacher. Exclude missing slots.
    order = teacher.masked_fill(mask, -torch.inf).argsort(descending=True, stable=True)
    logits = z.masked_fill(mask, -1e9).gather(1, order)
    logden = logits.flip(1).logcumsumexp(1).flip(1)
    return (
        (logden - logits).masked_fill(mask.gather(1, order), 0).sum(1)
        / (~mask).sum(1).clamp_min(1)
    ).mean()


def objective(name, scene, z, a, t, m, valid, teachers):
    if name == "Vision":
        m = m | ~valid
    y = t[..., 1].masked_fill(m, 0)
    logits = z.masked_fill(m, -1e9)
    # Exclude pages without an available image from the visual teacher objective.
    if name == "Vision":
        keep = (~m).any(1)
        return listnet(logits[keep], y[keep], m[keep]) if keep.any() else z.sum() * 0
    value = listnet(logits, y, m)
    if name == "SMAR":
        value = (
            mle(z, y, m)
            + mle(z, teachers[..., 0], m)
            + mle(z, teachers[..., 1], m | ~valid)
        )
    if name in ("MT", "B1", "B4"):
        for i, k in enumerate([2, 4 if scene == "search" else 3]):
            ok = ~m & torch.isfinite(t[..., k])
            if ok.any():
                p = a[..., i][ok]
                goal = t[..., k][ok]
                value = value + 0.1 * (
                    F.binary_cross_entropy_with_logits(p, goal)
                    if i == 0
                    else F.smooth_l1_loss(p.sigmoid(), goal)
                )
    return value
