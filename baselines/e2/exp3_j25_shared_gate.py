"""Exp 3: Joint J2.5 ablation (scene embedding + SINGLE shared visual gate across scenes).

Reuses exact common-window split, encoding, training steps, and seeds from e2/joint_scene.py
without modifying any historical outputs under runs/e2-mt/mt-joint-v1/.
"""

import json
import math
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

from multitask import Dataset, E1, FOLDS, OUT as MT, ROOT, bank, encode, losses, predict, save
from joint_scene import CUT, END, split
from evaluate_multitask import load as load_mt
from evaluate import score as e1_score
from compare import bootstrap

OUT = ROOT / "supplement-20261230" / "exp3_j25"
SEEDS = (2026, 2027, 2028)


class RankSharedGate(nn.Module):
    """Identical to J2 (scene embedding + shared visual projection) plus ONE shared visual gate."""

    def __init__(self, width):
        super().__init__()
        self.visual = True
        self.kind = "J2.5"
        self.scene = nn.Embedding(2, 8)
        self.encoder = nn.Sequential(
            nn.Linear(width + 8, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
        )
        self.head = nn.ModuleList([nn.Linear(64, 1)])
        self.project = nn.Sequential(
            nn.Linear(3584, 256), nn.ReLU(), nn.Linear(256, 64)
        )
        self.residual = nn.Linear(64, 1, bias=False)
        self.aux = nn.Linear(64, 2)
        self.shared_gate = nn.Linear(128, 1)

    def forward(self, x, v, valid, base, sid):
        x = torch.cat([x, self.scene.weight[sid].expand(*x.shape[:-1], -1)], dim=-1)
        h = self.encoder(x)
        z = base + self.head[0](h).squeeze(-1)
        r = self.project(v.float()) * valid[..., None]
        r = r * self.shared_gate(torch.cat([h, r], -1)).sigmoid()
        z = z + self.residual(r).squeeze(-1)
        h = h + r
        return z, self.aux(h)


def space():
    if shutil.disk_usage(OUT).free < 100 * 2**30:
        raise RuntimeError("disk free below 100 GiB")


def fit_j25(folder, datasets, seed, steps):
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "complete").exists():
        print(f"[Exp3] Skipping completed {folder.name}", flush=True)
        return
    space()
    torch.manual_seed(seed)
    model = RankSharedGate(datasets[0].x.shape[1]).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    bs = 32
    count = steps
    best = -np.inf
    picked = -1
    first = 0
    last = folder / "last.pt"
    if last.exists():
        ck = torch.load(last, weights_only=True)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        first, best, picked = ck["epoch"] + 1, ck["best"], ck["picked"]
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    targets = (None, None)
    for epoch in range(first, 30):
        if epoch - picked > 5:
            break
        space()
        torch.manual_seed(seed + epoch)
        model.train()
        batches = []
        for d in datasets:
            rng = np.random.default_rng([seed, epoch, d.sid])
            batches.append(
                np.concatenate(
                    [
                        rng.permutation(d.train)
                        for _ in range(math.ceil(count * bs / len(d.train)))
                    ]
                )[: count * bs]
            )
        for i in range(count):
            opt.zero_grad()
            total = 0
            for d, indices in zip(datasets, batches):
                x, v, valid, t, m = d.batch(indices[i * bs : (i + 1) * bs], True)
                z, a = model(x, v, valid, t[..., 0], d.sid)
                total = total + losses(z, a, t, m, targets) / len(datasets)
            if not torch.isfinite(total):
                raise ValueError("nonfinite loss")
            total.backward()
            norm = nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            if i == 0:
                print(
                    f"[Exp3] {folder.name} ep={epoch} loss={total.item():.5f} grad={norm.item():.4f}",
                    flush=True,
                )
        metrics = [
            e1_score(d.frame["val"], predict(model, d, "val")[:, 0])["NDCG@10"].mean()
            for d in datasets
        ]
        value = float(np.mean(metrics))
        print(
            f"[Exp3] {folder.name} ep={epoch} val={metrics} mean={value:.6f} "
            f"elapsed={time.monotonic() - start:.1f}s",
            flush=True,
        )
        if value > best:
            best, picked = value, epoch
            save(folder / "best.pt", model.state_dict())
        save(
            last,
            dict(
                model=model.state_dict(),
                optimizer=opt.state_dict(),
                epoch=epoch,
                best=best,
                picked=picked,
            ),
        )
    model.load_state_dict(torch.load(folder / "best.pt", weights_only=True))
    for d in datasets:
        for sp in ("val", "test"):
            pred = predict(model, d, sp)
            f = d.frame[sp][["qid", "candidate_id"]].copy()
            f[["score", "p_engage", "p_dwell"]] = pred
            f.to_parquet(folder / f"{d.scene}-{sp}.parquet", index=False)
    save(
        folder / "metrics.json",
        dict(
            best=best,
            epoch=picked,
            steps=count,
            batch_per_scene=bs,
            training_sizes=[len(d.train) for d in datasets],
            params=sum(p.numel() for p in model.parameters()),
            seconds=time.monotonic() - start,
            peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        ),
    )
    (folder / "complete").touch()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    scenes = ["search", "rec"]
    frames = [pd.read_parquet(MT / "audit" / s / "data.parquet") for s in scenes]
    data = []
    subsets = []
    masks = []
    for scene, d in zip(scenes, frames):
        tr, va = split(d, scene)
        sub = d[tr | va | d.fold.str.startswith("T")].reset_index(drop=True)
        subsets.append(sub)
        masks.append(split(sub, scene))
        plan = json.loads((E1[scene] / "coverage.json").read_text())["folds"]
        assert all(plan[f]["max_fit"] < g.start.min() for f, g in sub.groupby("fold"))
    arrays, spec = encode(subsets, [m[0] for m in masks])
    save(OUT / "preprocessing.json", spec)
    for i, s in enumerate(scenes):
        data.append(Dataset(s, subsets[i], arrays[i], *masks[i], bank(s)))
    assert [(len(d.train), len(d.val)) for d in data] == [(1441, 737), (40108, 1144)]
    steps = math.ceil(max(len(d.train) for d in data) / 32)
    print(f"[Exp3] Common window verified: steps={steps}", flush=True)

    for seed in SEEDS:
        fit_j25(OUT / f"J2.5-{seed}", data, seed, steps)

    # Compare J2.5 against historical J0..J4 on identical test frames
    joint_root = MT / "joint"
    summary_rows = []
    boot_rows = []
    pairs = [
        ("J3", "J2.5"),
        ("J2.5", "J2"),
        ("J2.5", "J1"),
        ("J2.5", "J0"),
        ("J4", "J2.5"),
        ("J3", "J2"),
        ("J3", "J1"),
    ]
    for d in data:
        scene = d.scene
        test = d.frame["test"]
        per_model = {}
        ndcg = {}
        mrr = {}
        ap = {}
        for m in ("J0", "J1", "J2", "J2.5", "J3", "J4"):
            seed_vals = []
            for seed in SEEDS:
                if m == "J2.5":
                    folder = OUT / f"J2.5-{seed}"
                elif m == "J0":
                    folder = joint_root / f"J0-{seed}" / scene
                else:
                    folder = joint_root / f"{m}-{seed}"
                p = load_mt(folder, scene, "test", test)
                sc = e1_score(test, p.score.values)
                ndcg[m] = ndcg.get(m, 0.0) + sc["NDCG@10"].values / len(SEEDS)
                mrr[m] = mrr.get(m, 0.0) + sc["MRR@10"].values / len(SEEDS)
                ap[m] = ap.get(m, 0.0) + sc["MAP@10"].values / len(SEEDS)
                seed_vals.append(sc.mean().to_dict())
            df_s = pd.DataFrame(seed_vals)
            summary_rows.append(
                dict(
                    scene=scene,
                    model=m,
                    ndcg10_mean=float(df_s["NDCG@10"].mean()),
                    ndcg10_std=float(df_s["NDCG@10"].std(ddof=0)),
                    mrr10_mean=float(df_s["MRR@10"].mean()),
                    map10_mean=float(df_s["MAP@10"].mean()),
                )
            )
            per_model[m] = df_s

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
                    delta_mrr10=float((mrr[a] - mrr[b]).mean()),
                    delta_map10=float((ap[a] - ap[b]).mean()),
                    sig_95=bool((res["low"] > 0) or (res["high"] < 0)),
                    **res,
                )
            )

    pd.DataFrame(summary_rows).to_csv(OUT / "exp3_j25_summary.csv", index=False)
    pd.DataFrame(boot_rows).to_csv(OUT / "exp3_j25_bootstrap.csv", index=False)
    (OUT / "exp3.done").touch()
    print("[Exp3] DONE", flush=True)


if __name__ == "__main__":
    main()
