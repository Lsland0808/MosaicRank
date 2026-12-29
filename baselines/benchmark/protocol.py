"""Binary qrels. Integrate analytically over every tied block, including cutoff ties."""

import numpy as np
import pandas as pd
from scipy.stats import rankdata

METRICS = ["NDCG@10", "MRR@10", "MAP@10", "MRR@100", "MAP@100"]


class Pages:
    def __init__(self, d):
        assert d.qid.is_monotonic_increasing and d.candidate_id.is_unique
        self.d = d
        self.first = d.drop_duplicates("qid")
        self.n = self.first.n.to_numpy()
        self.sizes = d.groupby("qid", sort=False).size().values
        self.mask = np.arange(self.sizes.max()) < self.sizes[:, None]
        self.y = self.dense(d.y.to_numpy())
        self.discount = 1 / np.log2(2 + np.arange(min(10, self.y.shape[1])))
        self.ideal = np.maximum(
            1,
            ((np.arange(len(self.discount)) < self.n[:, None]) * self.discount).sum(1),
        )
        self.idx = d.idx.to_numpy()

    def dense(self, x, fill=0.0):
        m = np.full(self.mask.shape, fill, dtype=float)
        m[self.mask] = np.asarray(x)
        return m

    def order(self, x, mode="neutral"):
        if len(x) != len(self.d) or not np.isfinite(x).all():
            raise ValueError("incomplete predictions")
        z = self.dense(x, -np.inf)
        if mode == "neutral":
            order = np.argsort(-z, kind="stable")
        else:
            key = (
                self.idx
                if mode == "legacy"
                else (
                    -self.idx
                    if mode == "reverse"
                    else np.random.default_rng(mode).random(len(x))
                )
            )
            order = np.lexsort((self.dense(key), -z), axis=1)
        return np.take_along_axis(z, order, 1), order

    def ranks(self, x, mode="neutral"):
        if mode == "neutral":
            return rankdata(-self.dense(x, -np.inf), axis=1, method="average")[
                self.mask
            ]
        return self.order(x, mode)[1].argsort(1)[self.mask] + 1

    def blocks(self, x, mode):
        z, order = self.order(x, mode)
        y = np.take_along_axis(self.y, order, 1)
        valid = self.mask
        change = np.ones_like(valid)
        if mode == "neutral":
            change[:, 1:] = z[:, 1:] != z[:, :-1]
        starts = np.flatnonzero(change[valid])
        lengths = np.diff(np.append(starts, len(x)))
        hits = np.add.reduceat(y[valid], starts)

        def expand(v):
            return self.dense(np.repeat(v, lengths))

        return order, expand(hits / lengths), starts, lengths, hits, expand

    def ndcg(self, x):
        p = self.blocks(x, "neutral")[1]
        return (p[:, : len(self.discount)] * self.discount).sum(1) / self.ideal

    def evaluate(self, x, mode="neutral"):
        order, p, starts, lengths, hits, expand = self.blocks(x, mode)
        ar = np.arange(1, p.shape[1] + 1)
        pos = np.broadcast_to(ar, p.shape)[self.mask]
        offset = ar - expand(pos[starts])
        prior = expand(
            (np.take_along_axis(self.y, order, 1).cumsum(1)[self.mask])[starts]
            - np.take_along_axis(self.y, order, 1)[self.mask][starts]
        )
        ap = (
            p
            * (1 + prior + offset * expand((hits - 1) / np.maximum(1, lengths - 1)))
            / ar
        )
        # Conditional hit probability given no preceding hit, sampled without replacement.
        hazard = np.clip(expand(hits) / np.maximum(1, expand(lengths) - offset), 0, 1)
        survival = np.cumprod(1 - hazard, axis=1)
        rr = hazard * np.column_stack([np.ones(len(p)), survival[:, :-1]]) / ar
        vals = [(p[:, : len(self.discount)] * self.discount).sum(1) / self.ideal]
        for k in [10, 100]:
            vals.extend([rr[:, :k].sum(1), ap[:, :k].sum(1) / np.clip(self.n, 1, k)])
        out = pd.DataFrame(np.column_stack(vals), columns=METRICS, index=self.first.qid)
        out.loc[self.n == 0] = 0
        out["tie10"] = ((expand(lengths) > 1) & self.mask)[:, :10].any(1)
        for col in ["engage", "normalized"]:
            if col in self.d:
                # Expected observed sum, with an explicit observation count.
                v = np.asarray(self.d[col], float)
                for tag, arr in [
                    (col, np.nan_to_num(v)),
                    (col + "_observed", np.isfinite(v)),
                ]:
                    a = np.take_along_axis(self.dense(arr), order, 1)[self.mask]
                    out[tag] = expand(np.add.reduceat(a, starts) / lengths)[:, :10].sum(
                        1
                    )
        return out
