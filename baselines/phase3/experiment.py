import os, fcntl
from data import *
from phase_train import fit, folder, test
from tree_oof import build
from fusion import merge, choose
from results import summarize, finish


def ndcg(d, z):
    return float(score(d, z)["NDCG@10"].mean())


def run(scene):
    root = OUT / scene
    cfg = config(scene)
    stage(root, "audit")
    assert torch.cuda.device_count() == 1 and os.environ["CUDA_VISIBLE_DEVICES"].isdigit()
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    with (OUT / "manifest.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        freeze(OUT / "manifest.json", dict(commit=head, seeds=list(SEEDS)))
    freeze(
        root / "manifest.json", dict(config=cfg, sources=sources(scene), commit=head)
    )
    d = dataset(scene, root)
    search = scene == "search"
    val = d.frame["val"]
    if search:
        child = subprocess.Popen(
            [sys.executable, "fusion.py"],
            env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        )
    names = list(cfg["new"])
    for name in ["S-D3"] if search else ["R-A1", "R-B4"]:
        fit(root, d, name, 2026, True)
    if search:
        for seed in SEEDS:
            fit(root, d, "S-D1", seed)
        if child.wait():
            raise RuntimeError("fusion worker failed")
        z = np.load(root / "tree.npy")
        assert np.isfinite(z).all()
        params = json.loads((root / "fusion.json").read_text())
    for name in names:
        for seed in SEEDS:
            fit(root, d, name, seed)
    if search:
        stage(root, "tree_oof")
        try:
            d.tree = torch.as_tensor(
                build(d.df, root, z), device="cuda", dtype=torch.float32
            )
        except (ValueError, AssertionError) as e:
            save(root / "skipped.json", dict(reason=str(e)))
        else:
            for name in cfg["conditional"]:
                fit(root, d, name, 2026, True)
                for seed in SEEDS:
                    fit(root, d, name, seed)
            names.extend(cfg["conditional"])
    stage(root, "validation")
    plan = {}

    def predictions(split, seed):
        frame = d.frame[split]
        p = {name: reused(scene, name, seed, split, frame) for name in cfg["reuse"]}
        for name in names:
            p[name] = (
                pd.read_parquet(folder(root, name, seed) / "val.parquet")
                if split == "val"
                else test(root, d, name, seed)
            )
        for a in p.values():
            assert np.array_equal(
                a.candidate_id, frame.candidate_id
            ) and np.array_equal(a.qid, frame.qid)
        scores = {k: a.score.values for k, a in p.items()}
        if not search:
            scores["R-B0"] = scores["R-A3"]
            return scores
        w = plan[str(seed)]
        scores["S-C0"] = tree = z[frame.index]
        scores["S-C1"] = base = fused(p["S-D0"], weights(seed))
        for i in (2, 3):
            scores[f"S-C{i}"] = merge(frame, tree, base, params[str(seed)][i - 2])
        for name in names:
            if name.startswith("S-D") and name != "S-D6":
                if split == "val":
                    w[name] = tune(frame, p[name])
                scores[name + "-fused"] = fused(p[name], w[name])
        return scores

    vs = {}
    for seed in SEEDS:
        plan[str(seed)] = {}
        vs[seed] = predictions("val", seed)

    def means():
        return {
            k: float(np.mean([ndcg(val, v[k]) for v in vs.values()])) for k in vs[2026]
        }

    if search:
        values = means()
        best = max(
            [k for k in values if k.startswith("S-D") and not k.endswith("fused")],
            key=values.get,
        )
        plan["D"] = best
        for seed, v in vs.items():
            w = choose(val, v["S-C0"], v[best])
            plan[str(seed)]["C4"] = w
            v["S-C4"] = merge(val, v["S-C0"], v[best], w)
    values = means()
    eligible = [k for k in values if k not in ("R-B0", "S-CD")]
    plan.update(validation=values, selected=max(eligible, key=values.get))
    freeze(root / "selected.json", plan)
    stage(root, "test", selected=plan["selected"])
    preds = {}
    for seed in SEEDS:
        v = predictions("test", seed)
        if search:
            v["S-C4"] = merge(
                d.frame["test"], v["S-C0"], v[best], plan[str(seed)]["C4"]
            )
        preds[seed] = v
    stage(root, "report")
    summarize(root, d, preds, plan, names)
    (root / "complete").touch()
    finish()
    stage(root, "completed")
