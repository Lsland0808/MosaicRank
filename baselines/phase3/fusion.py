from data import *
from tree_oof import original, standard


def components(d, x, y, k):
    if not k:
        return standard(d, x), standard(d, y)

    def rr(z):
        return 1 / (
            k
            + pd.Series(z)
            .groupby(d.qid.to_numpy())
            .rank(method="first", ascending=False)
            .to_numpy()
        )

    return rr(x), rr(y)


def merge(d, x, y, w):
    a, b = components(d, x, y, w["k"])
    return w["alpha"] * a + (1 - w["alpha"]) * b


def choose(d, x, y, rr=False):
    # Dense page arrays keep the validation grid independent of test scores.
    sizes = d.groupby("qid").size().values
    mask = np.arange(sizes.max()) < sizes[:, None]
    labels = np.zeros(mask.shape)
    labels[mask] = d.y
    discount = 1 / np.log2(np.arange(2, min(10, mask.shape[1]) + 2))
    n = d.drop_duplicates("qid").n.values
    ideal = np.maximum(1, (discount * (np.arange(len(discount)) < n[:, None])).sum(1))

    def dense(v):
        a = np.zeros(mask.shape)
        a[mask] = v
        return a

    results = []
    for k in [10, 30, 60] if rr else [0]:
        a, b = map(dense, components(d, x, y, k))
        for t in range(21):
            alpha = t / 20
            z = alpha * a + (1 - alpha) * b
            z[~mask] = -np.inf
            order = np.argsort(-z, kind="stable")[:, : len(discount)]
            value = (
                (np.take_along_axis(labels, order, axis=1) * discount).sum(1) / ideal
            ).mean()
            results.append((float(value), -abs(t - 10), -k, alpha))
    value, _, negk, alpha = max(results)
    return dict(alpha=alpha, k=-negk, ndcg=value)


if __name__ == "__main__":
    d = table("search")
    root = OUT / "search"
    z = original(d)
    np.save(root / "tree.npy", z)
    val = d[d.fold.eq("E")]
    picks = {}
    for seed in SEEDS:
        y = fused(reused("search", "S-D0", seed, "val", val), weights(seed))
        picks[str(seed)] = [choose(val, z[val.index], y, r) for r in [False, True]]
    save(root / "fusion.json", picks)
