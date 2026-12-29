from inputs import *
import lightgbm as lgb
from protocol import Pages


def matrix(d):
    # Fixed label-free projection makes raw dense modalities affordable for trees.
    rng = np.random.default_rng(2026)

    def proj(k):
        return torch.as_tensor(
            rng.normal(0, k**-0.5, (k, 32)), dtype=torch.float32, device="cuda"
        )

    def apply(v):
        w = proj(v.shape[1])
        return torch.cat([chunk.float() @ w for chunk in v.split(8192)])

    y = apply(d.visual)[d.rows] * d.valid[:, None]
    return torch.cat([d.x, apply(d.text), y, d.valid[:, None]], 1).cpu().numpy()


def tree(root, d, seed, x, smoke=False):
    path = root / ("smoke" if smoke else "fits") / f"Tree-{seed}"
    path.mkdir(exist_ok=True, parents=True)
    if (path / "trained").exists():
        return
    stage(root, "tree", seed=seed)

    def subset(ids):
        mask = np.repeat(np.isin(np.arange(len(d.starts)), ids), d.lengths)
        return lgb.Dataset(x[mask], label=d.df.y.values[mask], group=d.lengths[ids])

    train = subset(d.train[:128] if smoke else d.train)
    ids = d.val[:64] if smoke else d.val
    pages = Pages(d.frame["val"].iloc[: d.lengths[ids].sum()])

    def metric(z, data):
        return "neutral", pages.ndcg(z).mean(), True

    t = time.monotonic()
    model = lgb.train(
        dict(
            objective="lambdarank",
            metric="None",
            seed=seed,
            learning_rate=0.05,
            num_leaves=31,
            num_threads=4,
            verbosity=-1,
            feature_fraction=0.9,
        ),
        train,
        num_boost_round=2 if smoke else 1000,
        valid_sets=[subset(ids)],
        feval=metric,
        callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(25)],
    )
    model.save_model(str(path / "model.txt"))
    f = pages.d
    f[["qid", "candidate_id"]].assign(
        score=model.predict(x[f.index], num_threads=4)
    ).to_parquet(path / "val.parquet", index=False)
    save(
        path / "metrics.json",
        dict(elapsed=time.monotonic() - t, picked=model.best_iteration),
    )
    (path / "trained").touch()


def tree_test(root, d, seed, x):
    path = root / "fits" / f"Tree-{seed}"
    model = lgb.Booster(model_file=str(path / "model.txt"))
    f = d.frame["test"]
    v = x[f.index]
    dt = []
    for a in np.split(
        v[: d.lengths[d.test[:100]].sum()], d.lengths[d.test[:100][:-1]].cumsum()
    ):
        start = time.perf_counter()
        model.predict(a, num_threads=1)
        dt.append((time.perf_counter() - start) * 1000)
    start = time.perf_counter()
    z = model.predict(v, num_threads=4)
    save(
        path / "speed.json",
        dict(
            qps=len(d.test) / (time.perf_counter() - start),
            p50_ms=float(np.median(dt)),
            p95_ms=float(np.percentile(dt, 95)),
        ),
    )
    f[["qid", "candidate_id"]].assign(score=z).to_parquet(
        path / "test.parquet", index=False
    )
    (path / "complete").touch()
