import sys, json, hashlib, shutil, subprocess, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e2"))
from multitask import Dataset, bank, save, ROOT, E1, OUT as MT, score

OUT = ROOT / "benchmark/qilin-v1"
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


def table(scene):
    d = pd.read_parquet(MT / "audit" / scene / "data.parquet")
    ids = ["qid", "idx", "candidate_id", "pid", "y"]
    original = pd.read_parquet(E1[scene] / "pages.parquet", columns=ids)
    assert d.candidate_id.is_unique and d.qid.is_monotonic_increasing
    for c in ids:
        assert np.array_equal(d[c], original[c]), c
    return d


from protocol import Pages


def recent(raw, pages):
    assert (
        raw[["user", "start", "end", "pid", "y"]].notna().all().all()
        and (raw.start <= raw.end).all()
    )
    clicks = raw[raw.y == 1].sort_values(["end", "qid", "pid"])
    by = {k: (g.end.values, g.pid.values) for k, g in clicks.groupby("user")}
    hist = np.full((len(pages), 10), -1, dtype="int64")
    age = np.zeros(hist.shape, dtype="f")
    for i, (u, t) in enumerate(zip(pages.user, pages.start)):
        if u not in by:
            continue
        ends, ids = by[u]
        n = ends.searchsorted(t)
        if n:
            sl = slice(max(0, n - 10), n)
            m = min(10, n)
            hist[i, :m] = ids[sl]
            age[i, :m] = t - ends[sl]
    assert (age[hist >= 0] > 0).all()
    return hist, age


def prepare(scene, root):
    from build_features import features

    e = E1[scene]
    d = table(scene)
    coverage = json.loads((e / "coverage.json").read_text())["folds"]
    v = ROOT / f"e2-vision/{scene}-qwen2vl-v1"
    sources = [
        e / "coverage.json",
        e / "pages.parquet",
        e / "train.parquet",
        MT / "audit" / scene / "data.parquet",
        v / "note_index.parquet",
        v / "vision.done",
        v / "visual_features.npy",
        v / "visual_mask.npy",
    ]
    for fold, g in d.groupby("fold"):
        c = coverage[fold]
        assert c["max_fit"] < c["min_target"] <= g.start.min()
        for key in ["cross", "dcn"]:
            file = e / fold / key / "scores.parquet"
            p = pd.read_parquet(file).set_index("candidate_id", verify_integrity=True)
            np.testing.assert_allclose(p.score.loc[g.candidate_id], g[key], rtol=1e-6)
            sources.append(file)
    freeze(
        root / "manifest.json",
        dict(
            commit=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            seeds=list(SEEDS),
            files={str(f): digest(f) for f in sources},
        ),
    )
    # Rebuild percentile ranks and fit-only preprocessing, then permute equal initial scores.
    features(d, ["cross", "dcn"], root)
    x = np.load(root / "X.npy")
    d["tie"] = pd.util.hash_pandas_object(d[["qid", "pid"]], index=False)
    d = d.sort_values(["qid", "base", "tie"], ascending=[True, False, True])
    x = x[d.index]
    d = d.reset_index(drop=True)
    b = bank(scene)
    ds = Dataset(scene, d, x, d.fold.isin(list("BCD")), d.fold.eq("E"), b)
    assert (len(ds.train), len(ds.test), len(ds.frame["test"])) == (
        (40108, 11115, 179401) if scene == "rec" else (21270, 6192, 128191)
    )
    pages = d.iloc[ds.starts].reset_index(drop=True)
    h, age = recent(pd.read_parquet(e / "train.parquet"), pages)
    idx = b[1]

    def lookup(s, fill):
        return s.reindex(h.ravel(), fill_value=fill).values.reshape(h.shape)

    ds.hr = torch.as_tensor(lookup(idx.row, 0), device="cuda", dtype=torch.long)
    ds.hv = torch.as_tensor(lookup(idx.valid, False) & (h >= 0), device="cuda")
    ds.hm = torch.as_tensor(h >= 0, device="cuda")
    ds.age = torch.as_tensor(np.log1p(age), device="cuda")
    # Gather only the unique note embeddings needed in each time slice.
    ds.text = torch.empty((len(d), 768), device="cuda", dtype=torch.float16)
    ds.ht = torch.zeros((*h.shape, 768), device="cuda", dtype=torch.float16)
    hashes = {}
    for fold, part in pages.groupby("fold"):
        stage(root, "vectors", fold=fold)
        file = e / fold / "vectors/notes.npy"
        assert (file.parent / "complete").exists()
        a = np.load(file, mmap_mode="r")
        i = np.flatnonzero(d.fold.values == fold)
        j, k = np.where((h >= 0) & (pages.fold.values == fold)[:, None])
        ids, inv = np.unique(np.r_[d.pid.values[i], h[j, k]], return_inverse=True)
        assert ids.min() >= 0 and ids.max() < len(a)
        raw = a[ids]
        assert np.isfinite(raw).all()
        hashes[fold] = hashlib.sha256(raw.tobytes()).hexdigest()
        vectors = torch.as_tensor(raw, device="cuda", dtype=torch.float16)
        ds.text[i] = vectors[inv[: len(i)]]
        ds.ht[j, k] = vectors[inv[len(i) :]]
    freeze(root / "vectors.json", hashes)
    ds.pages = {s: Pages(f) for s, f in ds.frame.items()}
    ds.teachers = torch.zeros((len(d), 2), device="cuda")
    save(
        root / "audit.json",
        dict(
            history=int(ds.hm.sum()),
            history_visual=int(ds.hv.sum()),
            pages=len(pages),
            folds={f: [c["max_fit"], c["min_target"]] for f, c in coverage.items()},
        ),
    )
    return ds
