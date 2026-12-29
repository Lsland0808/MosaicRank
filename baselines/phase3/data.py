import sys, json, hashlib, shutil, subprocess, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e2"))
from multitask import Dataset, bank, save, ROOT, E1, OUT as MT, score
from evaluate_multitask import load, combine, indicators, tune

OUT = ROOT / "phase3/performance-v1"
SEEDS = (2026, 2027, 2028)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def freeze(path, obj):
    if path.exists():
        if json.loads(path.read_text()) != obj:
            raise ValueError(f"changed inputs {path}")
    else:
        save(path, obj)


def stage(root, name, **kw):
    if shutil.disk_usage(root).free < 100 * 2**30:
        raise RuntimeError("disk below 100 GiB")
    record = dict(stage=name, time=time.time(), **kw)
    print(record, flush=True)
    save(root / "status.json", record)


def config(scene):
    return json.loads((HERE / "configs" / f"{scene}.yaml").read_text())


def sources(scene):
    e = E1[scene]
    v = ROOT / f"e2-vision/{scene}-qwen2vl-v1"
    files = [
        e / "pages.parquet",
        e / "X.npy",
        e / "train.parquet",
        MT / "audit" / scene / "data.parquet",
        v / "vision.done",
        v / "note_index.parquet",
        v / "visual_mask.npy",
        v / "visual_features.npy",
    ]
    if scene == "search":
        files.extend(
            [
                e / "tree_2026/model.txt",
                e / "tree_2026/predictions.parquet",
                MT / scene / "fusion_weights.csv",
            ]
        )
    for i in config(scene)["reuse"].values():
        for seed in SEEDS:
            folder = MT / scene / f"MT-{scene[0].upper()}{i}-{seed}"
            assert (folder / "complete").exists()
            files.extend(
                [folder / f"{scene}-{split}.parquet" for split in ["val", "test"]]
            )
    return {str(f): digest(f) for f in files}


def table(scene):
    d = pd.read_parquet(MT / "audit" / scene / "data.parquet")
    ids = ["qid", "idx", "candidate_id", "pid", "y"]
    original = pd.read_parquet(E1[scene] / "pages.parquet", columns=ids)
    assert d.candidate_id.is_unique and d.qid.is_monotonic_increasing
    for c in ids:
        assert np.array_equal(d[c], original[c]), c
    return d


def dataset(scene, root):
    cfg = config(scene)
    d = table(scene)
    x = np.delete(np.load(E1[scene] / "X.npy"), [4, 9], axis=1)
    b = bank(scene)
    ds = Dataset(scene, d, x, d.fold.isin(list("BCD")), d.fold.eq("E"), b)
    assert [len(ds.train), len(ds.test)] == cfg["requests"]
    from history import attach

    attach(ds, b[1], root)
    return ds


def reused(scene, name, seed, split, d):
    n = config(scene)["reuse"][name]
    folder = MT / scene / f"MT-{scene[0].upper()}{n}-{seed}"
    p = load(folder, scene, split, d)
    assert np.array_equal(d.qid, p.qid)
    return p


def weights(seed):
    w = pd.read_csv(MT / "search/fusion_weights.csv")
    r = w[(w.model == "MT-S6") & (w.seed == seed)].iloc[0]
    return {k: float(r[k]) for k in ("intercept", "slope", "alpha", "beta")}


def fused(p, w):
    return combine(p, [w["intercept"], w["slope"]], w["alpha"], w["beta"])
