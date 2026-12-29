import lightgbm as lgb
from data import E1, save, table, np, pd

E = E1["search"]


def standard(d, z):
    g = pd.Series(np.asarray(z)).groupby(d.qid.to_numpy())
    return (
        (np.asarray(z) - g.transform("mean")) / g.transform("std", ddof=0).replace(0, 1)
    ).to_numpy()


def original(d):
    model = lgb.Booster(model_file=str(E / "tree_2026/model.txt"))
    x = np.load(E / "X.npy", mmap_mode="r")
    ids = d.fold.isin(["E", "T1", "T2"])
    z = np.zeros(len(d))
    z[ids] = model.predict(x[ids], num_threads=2)
    test = d.fold.isin(["T1", "T2"])
    p = (
        pd.read_parquet(E / "tree_2026/predictions.parquet")
        .set_index("candidate_id", verify_integrity=True)
        .loc[d.candidate_id[test]]
    )
    assert np.array_equal(p.qid, d.qid[test]) and np.allclose(
        z[test], p.score, atol=1e-6, rtol=1e-6
    )
    return z


def temporal(d, fold):
    target = d.fold.eq(fold)
    cutoff = d.start[target].min()
    source = d.fold.isin(["B"] if fold == "C" else ["B", "C"]) & d.n.gt(0)
    fit = source & d.end.lt(cutoff)
    if not fit.any() or not target.any() or d.end[fit].max() >= cutoff:
        raise ValueError("unsafe temporal split")
    if set(d.qid[fit]) & set(d.qid[target]):
        raise ValueError("overlap")
    return (
        fit,
        target,
        dict(
            cutoff=int(cutoff),
            latest=int(d.end[fit].max()),
            excluded=int(d.qid[source & ~fit].nunique()),
            train=int(d.qid[fit].nunique()),
        ),
    )


def build(d, root, z):
    folder = root / "tree_oof"
    folder.mkdir(exist_ok=True)
    x = np.load(E / "X.npy", mmap_mode="r")
    audit = {}
    out = z.copy()
    for fold in "CD":
        fit, target, audit[fold] = temporal(d, fold)
        part = d[fit]
        data = lgb.Dataset(
            x[fit],
            label=part.y.astype(int),
            group=part.groupby("qid", sort=False).size().values,
        )
        model = lgb.train(
            dict(
                objective="lambdarank",
                learning_rate=0.05,
                num_leaves=31,
                seed=2026,
                verbosity=-1,
                num_threads=4,
            ),
            data,
            num_boost_round=100,
        )
        out[target] = model.predict(x[target], num_threads=2)
        model.save_model(str(folder / f"{fold}.txt"))
    if not np.isfinite(out).all() or not d.candidate_id.is_unique:
        raise ValueError("bad OOF coverage")
    for f, sub in d[~d.fold.eq("B")].groupby("fold"):
        sub[["qid", "candidate_id"]].assign(score=out[sub.index]).to_parquet(
            folder / f"{f}.parquet", index=False
        )
    save(folder / "audit.json", audit)
    return standard(d, out)
