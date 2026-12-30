"""Exp 4: Unified Benchmark B4 component ablation (B4-nogate, B4-click, B4-attn).

Reuses read-only precomputed X.npy, vectors, vision bank, exact training protocol,
neutral-tie Pages.evaluate, and single-page latency benchmarking from benchmark/.
"""

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "e1"))
sys.path.insert(0, str(HERE.parent / "e2"))
sys.path.insert(0, str(HERE.parent / "benchmark"))

from inputs import Dataset, E1, OUT as BM_OUT, ROOT, SEEDS, bank, recent, save, table
from models.mlp import listnet
from personalization import objective
from protocol import Pages
from rankers import Ranker, batch
from compare import bootstrap

VARIANTS = ("B4-nogate", "B4-click", "B4-attn")


def load_scene_readonly(scene):
    """Read-only loader matching benchmark/inputs.py prepare() without modifying BM_OUT."""
    bm_dir = BM_OUT / scene
    d = table(scene)
    x = np.load(bm_dir / "X.npy")
    assert len(x) == len(d), (len(x), len(d))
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
    e = E1[scene]
    h, age = recent(pd.read_parquet(e / "train.parquet"), pages)
    idx = b[1]

    def lookup(s, fill):
        return s.reindex(h.ravel(), fill_value=fill).values.reshape(h.shape)

    ds.hr = torch.as_tensor(lookup(idx.row, 0), device="cuda", dtype=torch.long)
    ds.hv = torch.as_tensor(lookup(idx.valid, False) & (h >= 0), device="cuda")
    ds.hm = torch.as_tensor(h >= 0, device="cuda")
    ds.age = torch.as_tensor(np.log1p(age), device="cuda")

    audit = json.loads((bm_dir / "audit.json").read_text())
    assert int(ds.hm.sum()) == audit["history"] and int(ds.hv.sum()) == audit["history_visual"]

    ds.text = torch.empty((len(d), 768), device="cuda", dtype=torch.float16)
    ds.ht = torch.zeros((*h.shape, 768), device="cuda", dtype=torch.float16)
    expected_hashes = json.loads((bm_dir / "vectors.json").read_text())
    for fold, _ in pages.groupby("fold"):
        file = e / fold / "vectors/notes.npy"
        assert (file.parent / "complete").exists()
        a = np.load(file, mmap_mode="r")
        i = np.flatnonzero(d.fold.values == fold)
        j, k = np.where((h >= 0) & (pages.fold.values == fold)[:, None])
        ids, inv = np.unique(np.r_[d.pid.values[i], h[j, k]], return_inverse=True)
        raw = a[ids]
        assert hashlib.sha256(raw.tobytes()).hexdigest() == expected_hashes[fold], fold
        vectors = torch.as_tensor(raw, device="cuda", dtype=torch.float16)
        ds.text[i] = vectors[inv[: len(i)]]
        ds.ht[j, k] = vectors[inv[len(i) :]]
    ds.pages = {s: Pages(f) for s, f in ds.frame.items()}
    ds.teachers = torch.zeros((len(d), 2), device="cuda")
    print(f"[Exp4-{scene}] Read-only dataset verified against BM_OUT.", flush=True)
    return ds


class B4Variant(Ranker):
    """Exact Ranker('B4') backbone with isolated ablation modifications."""

    def __init__(self, width, variant):
        super().__init__(width, "B4")
        self.variant = variant
        # Keep self.name == "B4" so rankers.batch() supplies hist tensors automatically.
        if variant == "B4-nogate":
            del self.interact.gate
        elif variant == "B4-attn":
            self.transformer = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(64, 4, 128, 0.1, batch_first=True),
                2,
                enable_nested_tensor=False,
            )

    def _interact_nogate(self, h, hist):
        _, img, _, hv, _ = hist
        visual = self.image(img.float()) * hv[..., None]
        ok = hv
        safe = ok.clone()
        safe[:, 0] |= ~ok.any(1)
        r = self.interact.cross(
            h, visual, visual, key_padding_mask=~safe, need_weights=False
        )[0]
        return h + r * ok.any(1)[:, None, None]

    def forward(self, x, text, image, valid, base, mask, hist=None):
        t = self.text(text.float())
        v = self.image(image.float()) * valid[..., None]
        h = self.context(x) + t + v
        if self.variant == "B4-nogate":
            h = self._interact_nogate(h, hist)
        else:
            h = self.interact(self, h, t, v, valid, mask, hist, x, text, image)
        if self.variant == "B4-attn":
            h = self.transformer(h, src_key_padding_mask=mask) + h
        return base + self.head(h).squeeze(-1), self.aux(h)


def compute_loss(variant, scene, z, a, t, m, valid, teachers):
    if variant == "B4-click":
        y = t[..., 1].masked_fill(m, 0)
        return listnet(z.masked_fill(m, -1e9), y, m)
    return objective("B4", scene, z, a, t, m, valid, teachers)


@torch.inference_mode()
def predict(model, d, split):
    model.eval()
    ids = getattr(d, split)
    arr = []
    for i in range(0, len(ids), 32):
        z, a, _, mask, _, _ = batch(model, d, ids[i : i + 32])
        arr.append(torch.cat([z[..., None], a.sigmoid()], -1)[~mask].cpu().numpy())
    pred = np.concatenate(arr)
    assert np.isfinite(pred).all()
    p = d.frame[split][["qid", "candidate_id"]].copy()
    p[["score", "p_engage", "p_dwell"]] = pred
    return p.reset_index(drop=True)


def fit_and_eval(out_root, d, variant, seed):
    path = out_root / "fits" / f"{variant}-{seed}"
    path.mkdir(parents=True, exist_ok=True)
    if (path / "complete").exists():
        print(f"[Exp4-{d.scene}] Skipping completed {variant}-{seed}", flush=True)
        return
    if shutil.disk_usage(out_root).free < 100 * 2**30:
        raise RuntimeError("disk below 100 GiB")
    torch.manual_seed(seed)
    model = B4Variant(d.x.shape[1], variant).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    last = path / "last.pt"
    if last.exists():
        ck = torch.load(last, weights_only=True, map_location="cpu")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        torch.set_rng_state(ck["cpu"])
        torch.cuda.set_rng_state(ck["gpu"])
        state = {k: ck[k] for k in ("epoch", "best", "picked", "elapsed")}
    else:
        state = dict(epoch=-1, best=-np.inf, picked=-1, elapsed=0.0)

    ids = d.train
    if not (path / "trained").exists():
        torch.cuda.reset_peak_memory_stats()
        for epoch in range(state["epoch"] + 1, 30):
            if epoch - state["picked"] > 5:
                break
            start = time.monotonic()
            torch.manual_seed(seed + epoch)
            model.train()
            order = np.random.default_rng([seed, epoch, d.sid]).permutation(ids)
            first = None
            for i in range(0, len(order), 64):
                opt.zero_grad(set_to_none=True)
                group = order[i : i + 64]
                micro = max(1, min(64, 4096 // int(d.lengths[group].max())))
                total = 0
                for j in range(0, len(group), micro):
                    part = group[j : j + micro]
                    value = (
                        compute_loss(variant, d.scene, *batch(model, d, part))
                        * len(part)
                        / len(group)
                    )
                    if not torch.isfinite(value):
                        raise ValueError("nonfinite loss")
                    value.backward()
                    total = total + value.detach()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                )
                opt.step()
                if i == 0:
                    first = float(total)
            p = predict(model, d, "val")
            val = float(d.pages["val"].ndcg(p.score.values).mean())
            if val > state["best"]:
                state.update(best=val, picked=epoch)
                save(path / "best.pt", model.state_dict())
            state.update(epoch=epoch, elapsed=state["elapsed"] + time.monotonic() - start)
            save(
                last,
                dict(
                    **state,
                    model=model.state_dict(),
                    opt=opt.state_dict(),
                    cpu=torch.get_rng_state(),
                    gpu=torch.cuda.get_rng_state(),
                ),
            )
            print(
                f"[Exp4-{d.scene}] {variant}-{seed} ep={epoch+1} loss={first:.5f} "
                f"val={val:.6f} best={state['best']:.6f}",
                flush=True,
            )
        model.load_state_dict(torch.load(path / "best.pt", weights_only=True))
        predict(model, d, "val").to_parquet(path / "val.parquet", index=False)
        save(
            path / "metrics.json",
            {
                **{k: state[k] for k in ("best", "epoch", "picked", "elapsed")},
                "pages": len(ids),
                "params": sum(p.numel() for p in model.parameters()),
                "peak_mib": torch.cuda.max_memory_allocated() / 2**20,
            },
        )
        (path / "trained").touch()

    model.load_state_dict(torch.load(path / "best.pt", weights_only=True))
    model.eval()
    with torch.inference_mode():
        for i in range(5):
            batch(model, d, d.test[i : i + 1])
        torch.cuda.synchronize()
        times = []
        for i in range(100):
            t0 = time.perf_counter()
            batch(model, d, d.test[i : i + 1])
            torch.cuda.synchronize()
            times.append(1000 * (time.perf_counter() - t0))
        t0 = time.perf_counter()
        pred = predict(model, d, "test")
        seconds = time.perf_counter() - t0
    pred.to_parquet(path / "test.parquet", index=False)
    save(
        path / "speed.json",
        dict(
            p50_ms=float(np.median(times)),
            p95_ms=float(np.percentile(times, 95)),
            qps=len(d.test) / seconds,
        ),
    )
    (path / "complete").touch()


def summarize(out_root, d):
    scene = d.scene
    pg = d.pages["test"]
    bm_fits = BM_OUT / scene / "fits"
    all_models = list(VARIANTS) + ["B4", "B1", "MT", "Pool", "PRM", "SetRank", "Base"]

    ndcg = {}
    summary_rows = []
    eff_rows = []

    for name in all_models:
        seed_metrics = []
        seed_vals = []
        for seed in SEEDS:
            if name == "Base":
                z = pg.d.base.values
                m = pg.evaluate(z)
                seed_metrics.append(m.mean().to_dict())
                ndcg[name] = ndcg.get(name, 0.0) + m["NDCG@10"].values / len(SEEDS)
                continue
            folder = (
                out_root / "fits" / f"{name}-{seed}"
                if name in VARIANTS
                else bm_fits / f"{name}-{seed}"
            )
            p = pd.read_parquet(folder / "test.parquet")
            assert np.array_equal(p.candidate_id, pg.d.candidate_id) and np.array_equal(
                p.qid, pg.d.qid
            ), (name, seed)
            m = pg.evaluate(p.score.values)
            seed_metrics.append(m.mean().to_dict())
            ndcg[name] = ndcg.get(name, 0.0) + m["NDCG@10"].values / len(SEEDS)
            if (folder / "metrics.json").exists():
                met = json.loads((folder / "metrics.json").read_text())
                spd = json.loads((folder / "speed.json").read_text())
                seed_vals.append(met["best"])
                eff_rows.append(dict(scene=scene, model=name, seed=seed, **met, **spd))

        df_m = pd.DataFrame(seed_metrics)
        summary_rows.append(
            dict(
                scene=scene,
                model=name,
                ndcg10_mean=float(df_m["NDCG@10"].mean()),
                ndcg10_std=float(df_m["NDCG@10"].std(ddof=0)),
                mrr10_mean=float(df_m["MRR@10"].mean()),
                map10_mean=float(df_m["MAP@10"].mean()),
                val_ndcg10_mean=float(np.mean(seed_vals)) if seed_vals else np.nan,
            )
        )

    pairs = [
        ("B4", "B4-nogate"),
        ("B4", "B4-click"),
        ("B4-attn", "B4"),
        ("B4-attn", "B4-nogate"),
        ("B4-attn", "B4-click"),
        ("B4-attn", "B1"),
        ("B4-attn", "MT"),
        ("B4-attn", "Pool"),
        ("B4-attn", "PRM"),
        ("B4-attn", "SetRank"),
        ("B4-attn", "Base"),
        ("B4-nogate", "Base"),
        ("B4-click", "Base"),
        ("B4-nogate", "PRM"),
        ("B4-click", "PRM"),
    ]
    boot_rows = []
    for a, b in pairs:
        res = bootstrap(ndcg[a] - ndcg[b])
        boot_rows.append(
            dict(
                scene=scene,
                ours=a,
                reference=b,
                n=len(ndcg[a]),
                ours_ndcg10=float(ndcg[a].mean()),
                ref_ndcg10=float(ndcg[b].mean()),
                sig_95=bool((res["low"] > 0) or (res["high"] < 0)),
                **res,
            )
        )

    pd.DataFrame(summary_rows).to_csv(out_root / f"exp4_{scene}_summary.csv", index=False)
    pd.DataFrame(boot_rows).to_csv(out_root / f"exp4_{scene}_bootstrap.csv", index=False)
    pd.DataFrame(eff_rows).to_csv(out_root / f"exp4_{scene}_efficiency.csv", index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", required=True, choices=("search", "rec"))
    args = parser.parse_args()
    out_root = ROOT / "supplement-20261230" / "exp4_b4" / args.scene
    out_root.mkdir(parents=True, exist_ok=True)
    d = load_scene_readonly(args.scene)
    for variant in VARIANTS:
        for seed in SEEDS:
            fit_and_eval(out_root, d, variant, seed)
    summarize(out_root, d)
    (out_root / f"exp4_{args.scene}.done").touch()
    print(f"[Exp4-{args.scene}] DONE", flush=True)


if __name__ == "__main__":
    main()
