import fcntl
from inputs import *
from fit import folder
from rankers import A, B, ORDERED
from protocol import METRICS


def combo(p, w):
    a, b, scale, shift = w
    click = 1 / (1 + np.exp(-np.clip(scale * p.score.values + shift, -35, 35)))
    return click + a * p.p_engage.values + b * click * p.p_dwell.values


def calibrate(pg, p):
    from evaluate_multitask import calibrate as logistic

    intercept, slope = logistic(p.score.values, pg.d.y.values)
    options = []
    for a in [0, 0.05, 0.1, 0.2, 0.5]:
        for b in [0, 0.05, 0.1, 0.2, 0.5]:
            w = [a, b, float(slope), float(intercept)]
            options.append((pg.ndcg(combo(p, w)).mean(), -a - b, w))
    return max(options)[2]


def rrf(pg, t, n, w, mode="neutral"):
    a, k = w
    return a / (k + pg.ranks(t, mode)) + (1 - a) / (k + pg.ranks(n, mode))


def tune(pg, t, n):
    a, b = pg.ranks(t), pg.ranks(n)
    rows = []
    for k in [10, 30, 60]:
        for i in range(21):
            s = i / 20
            z = s / (k + a) + (1 - s) / (k + b)
            rows.append((pg.ndcg(z).mean(), -abs(i - 10), -k, s))
    _, _, k, s = max(rows)
    return [s, -k]


def read(root, seed, pg, split, w):
    scores = {"Base": pg.d.base.values}
    for name in ["Tree"] + A + B:
        p = pd.read_parquet(folder(root, name, seed) / f"{split}.parquet")
        if not np.array_equal(p.candidate_id, pg.d.candidate_id) or not np.array_equal(
            p.qid, pg.d.qid
        ):
            raise ValueError(name + " misalignment")
        scores[name] = p.score.values
        if name == "MT" and root.name == "search":
            if split == "val":
                w["aux"] = calibrate(pg, p)
            scores["MT-fused"] = combo(p, w["aux"])
    neural = scores.get("MT-fused", scores["MT"])
    if split == "val":
        w["rrf"] = tune(pg, scores["Tree"], neural)
    scores["RRF"] = rrf(pg, scores["Tree"], neural, w["rrf"])
    return scores


def select(root, d):
    pg = d.pages["val"]
    plan = {}
    values = []
    for seed in SEEDS:
        w = {}
        pred = read(root, seed, pg, "val", w)
        plan[str(seed)] = w
        values.append({k: float(pg.ndcg(v).mean()) for k, v in pred.items()})
    val = pd.DataFrame(values).mean().to_dict()

    def pick(names):
        return max(names, key=val.get)

    plan["validation"] = val
    plan["A"] = [
        pick([k for k in ["MT", "MT-fused", "RRF"] if k in val]),
        pick(["Base", "Tree"] + [k for k in A if k != "MT"]),
    ]
    plan["B"] = [pick(["B1", "B4"]), pick(["Pool", "PRM", "MIR"])]
    freeze(root / "selected.json", plan)
    return plan


def bootstrap(x):
    rng = np.random.default_rng(2026)
    v = np.concatenate(
        [x[rng.integers(len(x), size=(100, len(x)))].mean(1) for _ in range(100)]
    )
    obs = x.mean()
    return dict(
        delta=float(obs),
        low=float(np.quantile(v, 0.025)),
        high=float(np.quantile(v, 0.975)),
        p=float((1 + (np.abs(v - obs) >= abs(obs)).sum()) / 10001),
    )


def summarize(root, d, plan):
    out = root / "reports"
    out.mkdir(exist_ok=True)
    rows = []
    cost = []
    sens = []
    slices = []
    averages = {}
    pg = d.pages["test"]
    groups = pg.d.groupby("qid")
    strata = pd.DataFrame(
        dict(
            length=pd.cut(groups.size(), [0, 10, 30, np.inf]),
            visual=pd.cut(groups.cover.mean(), [-1, 0, 0.5, 1]),
            history=pd.cut(d.hm[d.test].sum(1).cpu().numpy(), [-1, 0, 3, 9, 10]),
            modality=groups.note_type.first()
            .astype(object)
            .where(groups.note_type.nunique() == 1, "mixed"),
        )
    )
    for seed in SEEDS:
        w = plan[str(seed)]
        pred = read(root, seed, pg, "test", w)
        for name, z in pred.items():
            path = folder(root, name, seed)
            if (path / "metrics.json").exists():
                cost.append(
                    dict(
                        model=name,
                        seed=seed,
                        **json.loads((path / "metrics.json").read_text()),
                        **json.loads((path / "speed.json").read_text()),
                    )
                )
            m = pg.evaluate(z)
            if seed == SEEDS[0]:
                # Reconstruct NDCG directly from average position discounts.
                a = pg.d.assign(pred=z).sort_values(
                    ["qid", "pred"], ascending=[True, False]
                )
                r = a.groupby("qid").cumcount() + 1
                gain = a.groupby(["qid", "pred"]).y.transform("mean")
                check = (gain * (r <= 10) / np.log2(r + 1)).groupby(
                    a.qid
                ).sum() / pg.ideal
                np.testing.assert_allclose(
                    check.values, m["NDCG@10"].values, atol=1e-10
                )
            averages[name] = averages.get(name, 0) + m["NDCG@10"].values / len(SEEDS)
            track = "B" if name in B else "A"
            rows.append(dict(track=track, model=name, seed=seed, **m.mean().to_dict()))
            for field in strata:
                for val, sub in m.groupby(strata[field], observed=True):
                    slices.append(
                        dict(
                            model=name,
                            seed=seed,
                            field=field,
                            bucket=str(val),
                            n=len(sub),
                            **sub.mean().to_dict(),
                        )
                    )
            for key in ["legacy", "reverse", *range(20)]:
                y = z
                if name == "RRF":
                    y = rrf(
                        pg,
                        pred["Tree"],
                        pred.get("MT-fused", pred["MT"]),
                        w["rrf"],
                        key,
                    )
                sens.append(
                    dict(
                        model=name,
                        seed=seed,
                        mode=str(key),
                        **pg.evaluate(y, key)[METRICS].mean().to_dict(),
                    )
                )
            if name in ORDERED:
                for key in [1001, 1002, 1003]:
                    v = np.load(path / f"input-{key}.npy")
                    sens.append(
                        dict(
                            model=name,
                            seed=seed,
                            mode=f"input-{key}",
                            **pg.evaluate(v)[METRICS].mean().to_dict(),
                        )
                    )
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "seeds.csv", index=False)
    avg = frame.drop(columns="seed").groupby(["track", "model"]).mean()
    avg["std"] = frame.groupby(["track", "model"])["NDCG@10"].std(ddof=0)
    avg["val"] = avg.index.get_level_values("model").map(plan["validation"])
    tests = []
    for track in ["A", "B"]:
        a, b = plan[track]
        tests.append(
            dict(
                scene=d.scene,
                track=track,
                ours=a,
                reference=b,
                **bootstrap(averages[a] - averages[b]),
            )
        )
        avg.loc[track].sort_values("NDCG@10", ascending=False).to_csv(
            out / f"{track}.csv"
        )
    pd.DataFrame(tests).to_csv(out / "tests.csv", index=False)
    s = pd.DataFrame(sens)
    s["rank"] = s.groupby(["seed", "mode"])["NDCG@10"].rank(ascending=False)
    s.to_csv(out / "sensitivity.csv", index=False)
    s[s["mode"].str.isdigit()].groupby("model")[["NDCG@10", "rank"]].agg(
        ["mean", "min", "max"]
    ).to_csv(out / "random_summary.csv")
    pd.DataFrame(cost).to_csv(out / "efficiency.csv", index=False)
    pd.DataFrame(slices).to_csv(out / "slices.csv", index=False)


def finish():
    with (OUT / "summary.lock").open("w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        roots = [OUT / k for k in ["search", "rec"]]
        if not all((r / "complete").exists() for r in roots):
            return
        dest = OUT / "reports"
        dest.mkdir(exist_ok=True)
        t = pd.concat(
            [pd.read_csv(r / "reports/tests.csv") for r in roots]
        ).sort_values("p")
        t["holm"] = np.minimum(
            1, np.maximum.accumulate(t.p.values * np.arange(4, 0, -1))
        )
        t["positive"] = (t.low > 0) & (t.holm < 0.05)
        t.to_csv(dest / "paired_bootstrap.csv", index=False)
        text = [
            "# Qilin 搜推重排统一协议",
            "E 折锁定比较对象，T1/T2 重复使用过，结论仅适用于本次候选与方法。中立同分期望无法消除日志自身的曝光偏差。",
            "```",
            t.to_string(index=False),
            "```",
        ]
        for r in roots:
            for track in "AB":
                frame = pd.read_csv(r / "reports" / f"{track}.csv")
                frame.to_csv(dest / f"{r.name}_{track}.csv", index=False)
                text.extend(
                    [f"## {r.name} {track}", "```", frame.to_string(index=False), "```"]
                )
        for tag in ["seeds", "sensitivity", "efficiency", "slices", "random_summary"]:
            pd.concat(
                [
                    pd.read_csv(r / "reports" / f"{tag}.csv").assign(scene=r.name)
                    for r in roots
                ]
            ).to_csv(dest / f"{tag}.csv", index=False)
        text.append(
            "模型均为统一输入适配版。成本为独立拟合和缓存后推理，树使用固定投影。RRF 需两路模型。SMAR 原协议资料核验另见 smar-original。"
        )
        (dest / "Benchmark_Report.md").write_text("\n\n".join(text))
