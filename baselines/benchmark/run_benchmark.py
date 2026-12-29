import os
from inputs import *
from trees import matrix, tree, tree_test
from rankers import A, B, SUPPORT
from fit import fit, teachers, test
from compare import select, summarize, finish, rrf


def run(scene):
    root = OUT / scene
    assert scene in E1 and os.environ["CUDA_VISIBLE_DEVICES"].isdigit()
    if (root / "complete").exists():
        finish()
        stage(root, "completed")
        return
    assert torch.cuda.device_count() == 1
    stage(root, "audit")
    d = prepare(scene, root)
    x = matrix(d)
    for name in ["MT", "B1"] if scene == "rec" else ["MT", "SetRank"]:
        fit(root, d, name, 2026, True)
    tree(root, d, 2026, x, True)
    smoke = root / "smoke"
    a = pd.read_parquet(smoke / "Tree-2026/val.parquet")
    b = pd.read_parquet(smoke / "MT/val.parquet")
    assert np.array_equal(a.candidate_id, b.candidate_id)
    pg = Pages(d.frame["val"].iloc[: len(a)])
    assert np.isfinite(pg.ndcg(rrf(pg, a.score, b.score, [0.5, 30]))).all()
    stage(root, "smoke-ok")
    for seed in SEEDS:
        fit(root, d, "MT", seed)
        fit(root, d, "MLP", seed)
        tree(root, d, seed, x)
    for name in [
        "Attention",
        "DLCM",
        "PRM-BASE",
        "SetRank",
        "Pool",
        "User",
        "PRM",
        "MIR",
        "B1",
        "B4",
        "Text",
        "Vision",
        "SMAR",
    ]:
        for seed in SEEDS:
            if name == "SMAR":
                teachers(root, d, seed)
            fit(root, d, name, seed)
    stage(root, "select")
    plan = select(root, d)
    stage(root, "test", A=plan["A"], B=plan["B"])
    for seed in SEEDS:
        tree_test(root, d, seed, x)
        for name in A + B + SUPPORT:
            test(root, d, name, seed)
    stage(root, "report")
    summarize(root, d, plan)
    (root / "complete").touch()
    finish()
    stage(root, "completed")


if __name__ == "__main__":
    run(sys.argv[1])
