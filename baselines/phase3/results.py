import fcntl
from data import *
from phase_train import folder


def paired(deltas):
    a = np.column_stack(list(deltas.values()))
    rng = np.random.default_rng(2026)
    est = a.mean(0)
    # Multinomial counts represent paired request resampling.
    out = []
    for i in range(100):
        ix = rng.integers(len(a), size=(100, len(a)))
        count = np.array([np.bincount(j, minlength=len(a)) for j in ix], dtype=float)
        out.append(count @ a / len(a))
    dist = np.vstack(out)
    low, high = np.quantile(dist, [0.025, 0.975], axis=0)
    p = (1 + (abs(dist - est) >= abs(est)).sum(0)) / 10001
    order = np.argsort(p)
    holm = np.empty_like(p)
    holm[order] = np.minimum(
        1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1))
    )
    return pd.DataFrame(
        dict(
            contrast=list(deltas),
            delta=est,
            low=low,
            high=high,
            p=p,
            holm=holm,
            positive=(low > 0) & (holm < 0.05),
        )
    )


def summarize(root, d, preds, plan, names):
    dest = root / "reports"
    dest.mkdir(exist_ok=True)
    frame = d.frame["test"]
    cfg = config(d.scene)
    buckets = frame.groupby("qid").agg(
        length=("pid", "size"), types=("note_type", "nunique"), cover=("cover", "mean")
    )
    buckets["history"] = d.hlen[d.test]
    buckets["modality"] = (
        frame.groupby("qid")
        .note_type.first()
        .astype(object)
        .where(buckets.types.eq(1), "mixed")
    )
    buckets["history"] = pd.cut(buckets.history, [-1, 0, 3, 9, 10])
    buckets["length"] = pd.cut(buckets.length, [0, 10, 30, np.inf])
    buckets["cover"] = pd.cut(buckets.cover, [-0.01, 0, 0.5, 1])
    summary = []
    slices = []
    means = {}
    for name in preds[2026]:
        frames = []
        for seed, p in preds.items():
            s = score(frame, p[name]).join(
                indicators(frame, p[name])[["engage", "normalized"]]
            )
            frames.append(s)
            summary.append(dict(model=name, seed=seed, **s.mean().to_dict()))
        avg = sum(frames) / len(frames)
        means[name] = avg["NDCG@10"].values
        summary.append(
            dict(
                model=name,
                seed="mean",
                val=plan["validation"][name],
                std=np.std([s["NDCG@10"].mean() for s in frames]),
                **avg.mean().to_dict(),
            )
        )
        for field in ["length", "cover", "history", "modality"]:
            for label, group in avg.groupby(buckets[field], observed=True):
                slices.append(
                    dict(
                        model=name,
                        field=field,
                        bucket=str(label),
                        n=len(group),
                        **group.mean().to_dict(),
                    )
                )
    ref = cfg["reference"]
    pd.DataFrame(summary).to_csv(dest / f"{d.scene}_ablation.csv", index=False)
    pd.DataFrame(slices).to_csv(dest / "slices.csv", index=False)
    assert abs(means[ref].mean() - cfg["baseline"]) < 0.00006
    delta = {
        f"{k} vs {ref}": v - means[ref]
        for k, v in means.items()
        if k not in (ref, "R-B0")
    }
    if d.scene == "rec":
        delta["interaction"] = (
            means["R-A3"] - means["R-A2"] - means["R-A1"] + means["R-A0"]
        )
    else:
        assert abs(means["S-C1"].mean() - 0.546912) < 0.00001
        for name in ("S-C2", "S-C3", "S-C4"):
            base = plan["D"] if name == "S-C4" else "S-C1"
            delta[name + " vs " + base] = means[name] - means[base]
        if "S-CD" in means:
            for name in ("S-C5", "S-C6"):
                delta[name + " vs S-CD"] = means[name] - means["S-CD"]
    stats = paired(delta)
    stats.to_csv(dest / "paired_bootstrap.csv", index=False)
    if d.scene == "rec":
        stats[stats.contrast.eq("interaction")].to_csv(
            dest / "interaction_effects.csv", index=False
        )
    costs = []
    for name in names:
        for seed in SEEDS:
            f = folder(root, name, seed)
            costs.append(
                dict(
                    model=name,
                    seed=seed,
                    **json.loads((f / "metrics.json").read_text()),
                    **json.loads((f / "speed.json").read_text()),
                )
            )
    pd.DataFrame(costs).to_csv(dest / "efficiency.csv", index=False)
    text = (
        f"## {d.scene} · 验证集选中 {plan['selected']}\n\n```\n"
        + pd.DataFrame(summary).query("seed == 'mean'").to_string(index=False)
        + "\n\n"
        + stats.to_string(index=False)
        + "\n```\n"
    )
    (dest / "report.md").write_text(text)


def finish():
    with (OUT / "report.lock").open("w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        roots = [OUT / s for s in ["rec", "search"]]
        if not all((r / "complete").exists() for r in roots):
            return
        dest = OUT / "reports"
        dest.mkdir(exist_ok=True)
        save(
            dest / "best_models.json",
            {r.name: json.loads((r / "selected.json").read_text()) for r in roots},
        )
        for name in [
            "rec_ablation",
            "search_ablation",
            "interaction_effects",
            "paired_bootstrap",
            "efficiency",
            "slices",
        ]:
            files = [r / "reports" / f"{name}.csv" for r in roots]
            pd.concat(
                [
                    pd.read_csv(p).assign(scene=p.parents[1].name)
                    for p in files
                    if p.exists()
                ]
            ).to_csv(dest / f"{name}.csv", index=False)
        text = "# Phase 3 搜推性能实验\n\nE 折选型，T1 与 T2 全量测试。三种子按请求取均值，差值为 NDCG@10，场景内 Holm 校正。成本仅统计新网络，单请求耗时不含上游特征与树预测。R-B0 复用 R-A3，S-CD 为 C–D 窗口对照。\n\n"
        (dest / "Phase3_Performance_Report.md").write_text(
            text + "\n\n".join((r / "reports/report.md").read_text() for r in roots)
        )
