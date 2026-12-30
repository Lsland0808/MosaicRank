"""Exp 1 (exploratory benchmark paired Bootstrap, overall + slices) & Exp 2 (Joint paired Bootstrap).

CPU-only, zero training, strictly read-only against historical runs.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "e1"))
sys.path.insert(0, str(HERE.parent / "e2"))

from inputs import E1, MT, OUT as BM_OUT, ROOT, SEEDS, recent, table
from compare import bootstrap, read
from evaluate import score as e1_score
from protocol import Pages

OUT = ROOT / "supplement-20261230" / "exp12_bootstrap"


def load_benchmark_test(scene):
    """Build test frame, Pages, and strata identically to benchmark/inputs.py without writing to BM_OUT."""
    d = table(scene)
    d["tie"] = pd.util.hash_pandas_object(d[["qid", "pid"]], index=False)
    d = d.sort_values(["qid", "base", "tie"], ascending=[True, False, True]).reset_index(
        drop=True
    )
    test = d[d.fold.str.startswith("T")].reset_index(drop=True)
    expected = (11115, 179401) if scene == "rec" else (6192, 128191)
    assert (test.qid.nunique(), len(test)) == expected, (
        scene,
        test.qid.nunique(),
        len(test),
    )
    pg = Pages(test)
    pages = pg.first.reset_index(drop=True)
    hist, _ = recent(pd.read_parquet(E1[scene] / "train.parquet"), pages)
    hist_len = (hist >= 0).sum(axis=1)
    groups = test.groupby("qid")
    strata = pd.DataFrame(
        dict(
            length=pd.cut(groups.size(), [0, 10, 30, np.inf]),
            visual=pd.cut(groups.cover.mean(), [-1, 0, 0.5, 1]),
            history=pd.cut(hist_len, [-1, 0, 3, 9, 10]),
            modality=groups.note_type.first()
            .astype(object)
            .where(groups.note_type.nunique() == 1, "mixed"),
        )
    )
    return pg, strata


def run_exp1():
    overall_pairs = {
        "search": [
            ("B4", "Base"),
            ("B4", "PRM"),
            ("B4", "Pool"),
            ("B4", "SetRank"),
            ("B4", "MIR"),
            ("B4", "DLCM"),
            ("B4", "B1"),
            ("B4", "MT"),
            ("MT", "Base"),
            ("MT", "SetRank"),
            ("MT", "DLCM"),
            ("MT", "MLP"),
            ("MT", "Attention"),
            ("MT", "PRM-BASE"),
            ("MT", "Tree"),
            ("MT", "SMAR"),
            ("MT-fused", "Base"),
            ("MT-fused", "MT"),
            ("RRF", "Base"),
            ("RRF", "MT"),
            ("RRF", "Tree"),
            ("RRF", "MLP"),
            ("B1", "Pool"),
        ],
        "rec": [
            ("B4", "Base"),
            ("B4", "PRM"),
            ("B4", "Pool"),
            ("B4", "SetRank"),
            ("B4", "MIR"),
            ("B4", "DLCM"),
            ("B4", "B1"),
            ("B4", "MT"),
            ("MT", "Base"),
            ("MT", "SetRank"),
            ("MT", "DLCM"),
            ("MT", "MLP"),
            ("MT", "Attention"),
            ("MT", "PRM-BASE"),
            ("MT", "Tree"),
            ("RRF", "Base"),
            ("RRF", "SetRank"),
            ("RRF", "DLCM"),
            ("RRF", "B4"),
            ("RRF", "MT"),
            ("RRF", "Tree"),
        ],
    }
    target_slices = [
        ("length", "(30.0, inf]"),
        ("visual", "(0.5, 1.0]"),
        ("modality", "mixed"),
        ("history", "(9, 10]"),
    ]
    slice_pairs = [
        ("B4", "Base"),
        ("B4", "PRM"),
        ("B4", "Pool"),
        ("MT", "Base"),
        ("MT", "SetRank"),
    ]

    hist_pb = pd.read_csv(BM_OUT / "reports/paired_bootstrap.csv")
    overall_rows = []
    slice_rows = []

    for scene in ("search", "rec"):
        print(f"[Exp1] Loading {scene} ...", flush=True)
        root = BM_OUT / scene
        plan = json.loads((root / "selected.json").read_text())
        pg, strata = load_benchmark_test(scene)

        ndcg = {}
        mrr = {}
        ap = {}
        for seed in SEEDS:
            w = plan[str(seed)]
            pred = read(root, seed, pg, "test", w)
            for name, z in pred.items():
                ev = pg.evaluate(z)
                ndcg[name] = ndcg.get(name, 0.0) + ev["NDCG@10"].values / len(SEEDS)
                mrr[name] = mrr.get(name, 0.0) + ev["MRR@10"].values / len(SEEDS)
                ap[name] = ap.get(name, 0.0) + ev["MAP@10"].values / len(SEEDS)

        # Consistency gate against historical paired_bootstrap.csv
        if scene == "rec":
            check = bootstrap(ndcg["B4"] - ndcg["PRM"])
            ref = hist_pb[(hist_pb.scene == "rec") & (hist_pb.track == "B")].iloc[0]
            assert abs(check["delta"] - float(ref.delta)) < 1e-6, (
                check["delta"],
                ref.delta,
            )
            assert abs(check["low"] - float(ref.low)) < 1e-6, (check["low"], ref.low)
            assert abs(check["high"] - float(ref.high)) < 1e-6, (
                check["high"],
                ref.high,
            )
            print(
                f"[Exp1] Consistency gate PASSED: Rec B4-PRM delta={check['delta']:.6f} "
                f"[{check['low']:.6f}, {check['high']:.6f}]",
                flush=True,
            )

        for a, b in overall_pairs[scene]:
            res = bootstrap(ndcg[a] - ndcg[b])
            overall_rows.append(
                dict(
                    scene=scene,
                    type="exploratory_posthoc",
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

        for field, bucket in target_slices:
            mask = strata[field].astype(str).to_numpy() == bucket
            n_req = int(mask.sum())
            assert n_req > 0, (scene, field, bucket)
            for a, b in slice_pairs:
                res = bootstrap(ndcg[a][mask] - ndcg[b][mask])
                slice_rows.append(
                    dict(
                        scene=scene,
                        type="exploratory_posthoc",
                        field=field,
                        bucket=bucket,
                        n=n_req,
                        ours=a,
                        reference=b,
                        ours_ndcg10=float(ndcg[a][mask].mean()),
                        ref_ndcg10=float(ndcg[b][mask].mean()),
                        delta_mrr10=float((mrr[a][mask] - mrr[b][mask]).mean()),
                        delta_map10=float((ap[a][mask] - ap[b][mask]).mean()),
                        sig_95=bool((res["low"] > 0) or (res["high"] < 0)),
                        **res,
                    )
                )

    pd.DataFrame(overall_rows).to_csv(OUT / "exp1_overall_bootstrap.csv", index=False)
    pd.DataFrame(slice_rows).to_csv(OUT / "exp1_slice_bootstrap.csv", index=False)
    print(
        f"[Exp1] Wrote {len(overall_rows)} overall rows & {len(slice_rows)} slice rows.",
        flush=True,
    )


def run_exp2():
    joint_root = MT / "joint"
    models = ["J0", "J1", "J2", "J3", "J4"]
    pairs = [
        ("J3", "J1"),
        ("J3", "J2"),
        ("J3", "J0"),
        ("J4", "J1"),
        ("J4", "J2"),
        ("J4", "J0"),
        ("J4", "J3"),
        ("J2", "J1"),
        ("J1", "J0"),
        ("J2", "J0"),
    ]
    rows = []
    for scene in ("search", "rec"):
        print(f"[Exp2] Loading joint {scene} ...", flush=True)
        d = pd.read_parquet(MT / "audit" / scene / "data.parquet")
        test = d[d.fold.str.startswith("T")].reset_index(drop=True)
        ndcg = {}
        mrr = {}
        ap = {}
        for m in models:
            for seed in SEEDS:
                folder = (
                    joint_root / f"{m}-{seed}" / scene
                    if m == "J0"
                    else joint_root / f"{m}-{seed}"
                )
                p = pd.read_parquet(folder / f"{scene}-test.parquet")
                assert p.candidate_id.tolist() == test.candidate_id.tolist(), (
                    m,
                    seed,
                    scene,
                )
                sc = e1_score(test, p.score.values)
                ndcg[m] = ndcg.get(m, 0.0) + sc["NDCG@10"].values / len(SEEDS)
                mrr[m] = mrr.get(m, 0.0) + sc["MRR@10"].values / len(SEEDS)
                ap[m] = ap.get(m, 0.0) + sc["MAP@10"].values / len(SEEDS)

        # Consistency check against negative_transfer.csv (delta must match within 1e-6)
        hist_nt = pd.read_csv(joint_root / scene / "negative_transfer.csv")
        for _, r in hist_nt.iterrows():
            if r.model in ndcg and r.reference in ndcg:
                d_obs = float((ndcg[r.model] - ndcg[r.reference]).mean())
                assert abs(d_obs - float(r.delta)) < 1e-6, (
                    scene,
                    r.model,
                    r.reference,
                    d_obs,
                    r.delta,
                )
        print(f"[Exp2] Consistency gate PASSED for {scene}.", flush=True)

        for a, b in pairs:
            res = bootstrap(ndcg[a] - ndcg[b])
            rows.append(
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

    pd.DataFrame(rows).to_csv(OUT / "exp2_joint_bootstrap.csv", index=False)
    print(f"[Exp2] Wrote {len(rows)} joint bootstrap rows.", flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    run_exp1()
    run_exp2()
    (OUT / "exp12.done").touch()
    print("[Exp12] DONE", flush=True)


if __name__ == "__main__":
    main()
