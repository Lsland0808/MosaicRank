"""Exp 6 / E4: In-impression Image-Text & Video Mixed Ranking (testing H4).

Zero-training evaluation reusing frozen test/val predictions from:
  - B4 (3-seed ensemble mean score: 2026, 2027, 2028)
  - MT (3-seed ensemble mean score: 2026, 2027, 2028)
  - G3-decoupled (generative Top-10 order -> rank-normalized utility)

Strategies (strictly rerank Top-K, K=min(10, n); preserve positions 11..n in original order):
  1. Direct
  2. MMR (marginal relevance penalty on note_type, taxonomy1_id, taxonomy2_id)
  3. FixedQuota (scene val natural-ratio minimum quotas for image-text & video in Top-10)
  4. TypeCalib (per scene x note_type Isotonic calibration fit strictly on val.parquet)
  5. Calib+FeasibleQuota+Scatter (TypeCalib + supply-aware feasible quota + new tax1 bonus + adj scatter)
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

SEEDS = [2026, 2027, 2028]
RUNS_ROOT = Path("/root/lixuanlin/project1/runs")
OUT_ROOT = RUNS_ROOT / "supplement-20261230/exp6_e4_mix"


def ndcg_mrr_page(y: np.ndarray, k: int = 10, n_pos: Optional[int] = None) -> Tuple[float, float]:
    kk = min(k, len(y))
    total_pos = int(y.sum()) if n_pos is None else int(n_pos)
    if kk == 0 or total_pos <= 0:
        return 0.0, 0.0
    gains = y[:kk]
    discounts = 1.0 / np.log2(np.arange(2, kk + 2))
    dcg = float(np.sum(gains * discounts))
    ideal_len = min(kk, total_pos)
    idcg = float(np.sum(discounts[:ideal_len]))
    ndcg = dcg / idcg if idcg > 0 else 0.0
    hits = np.flatnonzero(gains > 0)
    mrr = float(1.0 / (hits[0] + 1)) if len(hits) > 0 else 0.0
    return ndcg, mrr


def minmax_norm(scores: np.ndarray) -> np.ndarray:
    s_min = float(np.min(scores))
    s_max = float(np.max(scores))
    if s_max - s_min < 1e-12:
        return np.zeros_like(scores, dtype=np.float64)
    return (scores - s_min) / (s_max - s_min)


def build_sim_matrix(nt: np.ndarray, t1: np.ndarray, t2: np.ndarray) -> np.ndarray:
    same_nt = (nt[:, None] == nt[None, :]).astype(np.float64)
    t1_valid = (t1[:, None] >= 0) & (t1[None, :] >= 0)
    t2_valid = (t2[:, None] >= 0) & (t2[None, :] >= 0)
    same_t1 = ((t1[:, None] == t1[None, :]) & t1_valid).astype(np.float64)
    same_t2 = ((t2[:, None] == t2[None, :]) & t2_valid).astype(np.float64)
    return 0.4 * same_nt + 0.4 * same_t1 + 0.2 * same_t2


def rerank_direct(base_order: np.ndarray) -> np.ndarray:
    return base_order.copy()


def rerank_mmr(
    base_order: np.ndarray,
    rel: np.ndarray,
    sim: np.ndarray,
    lam: float,
    k: int = 10,
) -> np.ndarray:
    n = len(base_order)
    kk = min(k, n)
    if kk <= 1:
        return base_order.copy()
    chosen: List[int] = []
    remaining = list(base_order.tolist())
    # First pick highest relevance (stable tie-break by base_order)
    first_pos = int(np.argmax([rel[i] for i in remaining]))
    chosen.append(remaining.pop(first_pos))
    while len(chosen) < kk:
        best_val = -1e18
        best_pos = 0
        for pos, idx in enumerate(remaining):
            max_sim = max(sim[idx, c] for c in chosen)
            val = (1.0 - lam) * rel[idx] - lam * max_sim
            if val > best_val + 1e-12:
                best_val = val
                best_pos = pos
        chosen.append(remaining.pop(best_pos))
    return np.asarray(chosen + remaining, dtype=np.int64)


def _feasible_pick_ok(
    pick_type: int,
    rem_slots_after: int,
    need_v: int,
    need_i: int,
    avail_v_after: int,
    avail_i_after: int,
) -> bool:
    nv = max(0, need_v - (1 if pick_type == 2 else 0))
    ni = max(0, need_i - (1 if pick_type == 1 else 0))
    if nv + ni > rem_slots_after:
        return False
    if nv > avail_v_after or ni > avail_i_after:
        return False
    return True


def rerank_quota(
    base_order: np.ndarray,
    rel: np.ndarray,
    nt: np.ndarray,
    t1: np.ndarray,
    q_video: int,
    q_img: int,
    beta_scatter: float = 0.0,
    gamma_new_tax1: float = 0.0,
    k: int = 10,
) -> Tuple[np.ndarray, bool, bool]:
    """Select Top-K subject to feasible min quotas for video (note_type=2) and img (note_type=1).

    Returns (perm, constraint_satisfied, supply_shortage).
    """
    n = len(base_order)
    kk = min(k, n)
    if kk <= 1:
        return base_order.copy(), True, False

    tot_v = int(np.sum(nt == 2))
    tot_i = int(np.sum(nt == 1))
    target_v = min(q_video, tot_v, kk)
    target_i = min(q_img, tot_i, kk)
    shortage = (tot_v < q_video) or (tot_i < q_img)
    # If sum exceeds kk, trim proportionally while preserving at least 1 if available
    while target_v + target_i > kk:
        if target_v >= target_i and target_v > 0:
            target_v -= 1
        elif target_i > 0:
            target_i -= 1

    need_v = target_v
    need_i = target_i
    avail_v = tot_v
    avail_i = tot_i

    chosen: List[int] = []
    used_t1 = set()
    remaining = list(base_order.tolist())

    for slot in range(kk):
        rem_slots_after = kk - slot - 1
        prev_nt = int(nt[chosen[-1]]) if chosen else -1
        prev_t1 = int(t1[chosen[-1]]) if chosen else -1
        best_val = -1e18
        best_pos = -1

        for pos, idx in enumerate(remaining):
            tp = int(nt[idx])
            av_v_after = avail_v - (1 if tp == 2 else 0)
            av_i_after = avail_i - (1 if tp == 1 else 0)
            if not _feasible_pick_ok(tp, rem_slots_after, need_v, need_i, av_v_after, av_i_after):
                continue
            val = float(rel[idx])
            if gamma_new_tax1 > 0.0:
                tx = int(t1[idx])
                if tx >= 0 and tx not in used_t1:
                    val += gamma_new_tax1
            if beta_scatter > 0.0 and chosen:
                dup = 0.0
                if tp == prev_nt:
                    dup += 0.5
                tx = int(t1[idx])
                if tx >= 0 and tx == prev_t1:
                    dup += 0.5
                val -= beta_scatter * dup
            if val > best_val + 1e-12:
                best_val = val
                best_pos = pos

        if best_pos < 0:
            best_pos = 0  # safety fallback (unreachable for feasible quotas)
        picked = remaining.pop(best_pos)
        chosen.append(picked)
        tp = int(nt[picked])
        if tp == 2:
            avail_v -= 1
            need_v = max(0, need_v - 1)
        elif tp == 1:
            avail_i -= 1
            need_i = max(0, need_i - 1)
        tx = int(t1[picked])
        if tx >= 0:
            used_t1.add(tx)

    perm = np.asarray(chosen + remaining, dtype=np.int64)
    sat = (need_v == 0) and (need_i == 0)
    return perm, sat, shortage


def page_metrics(
    y: np.ndarray,
    nt: np.ndarray,
    t1: np.ndarray,
    perm: np.ndarray,
    k: int = 10,
    n_pos: Optional[int] = None,
) -> Dict[str, float]:
    kk = min(k, len(perm))
    y_p = y[perm]
    nt_p = nt[perm[:kk]]
    t1_p = t1[perm[:kk]]
    ndcg, mrr = ndcg_mrr_page(y_p, k=k, n_pos=n_pos)
    vid_share = float(np.mean(nt_p == 2)) if kk > 0 else 0.0
    dual_cov = float((np.any(nt_p == 1)) and (np.any(nt_p == 2)))
    t1_valid = t1_p[t1_p >= 0]
    tax1_cov = float(len(np.unique(t1_valid)))
    if kk >= 2:
        adj_nt = float(np.mean(nt_p[1:] == nt_p[:-1]))
        valid_pairs = (t1_p[1:] >= 0) & (t1_p[:-1] >= 0)
        adj_t1 = float(np.mean((t1_p[1:] == t1_p[:-1]) & valid_pairs))
        adj_dup = 0.5 * (adj_nt + adj_t1)
    else:
        adj_dup = 0.0
    return {
        "ndcg10": ndcg,
        "mrr10": mrr,
        "video10": vid_share,
        "dual_type_cov10": dual_cov,
        "tax1_cov10": tax1_cov,
        "adj_dup10": adj_dup,
    }


def paired_bootstrap(vals_a: np.ndarray, vals_b: np.ndarray, reps: int = 10000, seed: int = 42) -> Dict[str, float]:
    d = vals_a - vals_b
    n = len(d)
    if n == 0:
        return {"n": 0, "delta": 0.0, "low": 0.0, "high": 0.0, "p": 1.0}
    delta = float(np.mean(d))
    rng = np.random.default_rng(seed)
    means = np.empty(reps, dtype=np.float64)
    for s in range(0, reps, 500):
        b = min(500, reps - s)
        idx = rng.integers(0, n, size=(b, n))
        means[s : s + b] = d[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    p = float((1 + np.sum(np.abs(means - delta) >= abs(delta))) / (reps + 1))
    return {"n": int(n), "delta": delta, "low": float(lo), "high": float(hi), "p": p}


def fit_type_calibrators(df_val: pd.DataFrame) -> Tuple[Dict[int, IsotonicRegression], Dict[int, Dict]]:
    cals: Dict[int, IsotonicRegression] = {}
    info: Dict[int, Dict] = {}
    for tp in (1, 2):
        sub = df_val[df_val["note_type"] == tp]
        xs = sub["score"].to_numpy(np.float64)
        ys = (sub["y"].to_numpy(np.float64) > 0).astype(np.float64)
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        iso.fit(xs, ys)
        cals[tp] = iso
        # Also fit Platt for diagnostic comparison
        lr = LogisticRegression(C=1.0)
        lr.fit(xs.reshape(-1, 1), ys.astype(int))
        p_iso = iso.predict(xs)
        p_lr = lr.predict_proba(xs.reshape(-1, 1))[:, 1]
        info[tp] = {
            "n_val": int(len(sub)),
            "pos_rate": round(float(ys.mean()), 5),
            "raw_mean": round(float(xs.mean()), 5),
            "iso_brier": round(float(np.mean((p_iso - ys) ** 2)), 6),
            "platt_brier": round(float(np.mean((p_lr - ys) ** 2)), 6),
        }
    return cals, info


def apply_type_calibrators(df: pd.DataFrame, cals: Dict[int, IsotonicRegression]) -> np.ndarray:
    scores = df["score"].to_numpy(np.float64)
    nts = df["note_type"].to_numpy(np.int64)
    out = np.empty_like(scores)
    for tp in (1, 2):
        m = nts == tp
        if np.any(m):
            # Tiny monotonic tie-break using raw score
            out[m] = cals[tp].predict(scores[m]) + 1e-9 * scores[m]
    other = (nts != 1) & (nts != 2)
    if np.any(other):
        out[other] = scores[other]
    return out


def load_pages_and_predictions(scene: str, ranker: str) -> Tuple[Optional[List[Dict]], List[Dict], Optional[float]]:
    """Return (val_pages_or_None, test_pages, seed2026_direct_ndcg_or_None)."""
    pg_path = RUNS_ROOT / f"benchmark/qilin-v1/{scene}/pages.parquet"
    pg = pd.read_parquet(
        pg_path,
        columns=["qid", "fold", "idx", "candidate_id", "y", "n", "note_type", "taxonomy1_id", "taxonomy2_id"],
    )
    pg["note_type"] = pg["note_type"].fillna(1).astype(np.int64)
    pg["taxonomy1_id"] = pd.factorize(pg["taxonomy1_id"].where(pg["taxonomy1_id"].notna() & (pg["taxonomy1_id"].astype(str) != "")))[0].astype(np.int64)
    pg["taxonomy2_id"] = pd.factorize(pg["taxonomy2_id"].where(pg["taxonomy2_id"].notna() & (pg["taxonomy2_id"].astype(str) != "")))[0].astype(np.int64)
    pg["y"] = pg["y"].fillna(0).astype(np.float64)

    def pack_pages(df: pd.DataFrame, score_col: str, order_map: Optional[Dict[int, np.ndarray]] = None) -> List[Dict]:
        pages = []
        for qid, g in df.groupby("qid", sort=True):
            g = g.sort_values("idx", kind="mergesort")
            n = len(g)
            cids = g["candidate_id"].to_numpy()
            y = g["y"].to_numpy(np.float64)
            nt = g["note_type"].to_numpy(np.int64)
            t1 = g["taxonomy1_id"].to_numpy(np.int64)
            t2 = g["taxonomy2_id"].to_numpy(np.int64)
            if order_map is not None:
                base_ord = np.asarray(order_map[int(qid)], dtype=np.int64)
                assert len(base_ord) == n and set(base_ord.tolist()) == set(range(n)), f"Invalid G3 order for qid={qid}"
                scores = np.empty(n, dtype=np.float64)
                ranks = np.arange(n, dtype=np.float64)
                scores[base_ord] = 1.0 - ranks / max(n - 1, 1)
                cal_scores = scores
            else:
                scores = g[score_col].to_numpy(np.float64)
                base_ord = np.argsort(-scores, kind="mergesort").astype(np.int64)
                cal_scores = g["cal_score"].to_numpy(np.float64) if "cal_score" in g.columns else scores
            pages.append(
                {
                    "qid": int(qid),
                    "n": n,
                    "n_pos": int(g["n"].iloc[0]),
                    "candidate_id": cids,
                    "y": y,
                    "nt": nt,
                    "t1": t1,
                    "t2": t2,
                    "score": scores,
                    "cal_score": cal_scores,
                    "base_order": base_ord,
                    "is_mixed": int(len(np.unique(nt)) > 1),
                }
            )
        return pages

    if ranker == "G3-decoupled":
        te_pg = pg[pg["fold"].isin(["T1", "T2"])].copy()
        rows = []
        for p in sorted(glob.glob(str(RUNS_ROOT / f"e3-g3/qwen25-3b-v1/decoupled/{scene}/test/part-*.json"))):
            rows.extend(json.load(open(p))["rows"])
        order_map = {int(r["qid"]): np.asarray(r["order"], dtype=np.int64) for r in rows}
        test_pages = pack_pages(te_pg, "score", order_map=order_map)
        return None, test_pages, None

    # Discriminative 3-seed ensemble (B4 / MT)
    val_parts = []
    test_parts = []
    for s in SEEDS:
        vp = RUNS_ROOT / f"benchmark/qilin-v1/{scene}/fits/{ranker}-{s}/val.parquet"
        tp = RUNS_ROOT / f"benchmark/qilin-v1/{scene}/fits/{ranker}-{s}/test.parquet"
        val_parts.append(pd.read_parquet(vp, columns=["qid", "candidate_id", "score"]).rename(columns={"score": f"s_{s}"}))
        test_parts.append(pd.read_parquet(tp, columns=["qid", "candidate_id", "score"]).rename(columns={"score": f"s_{s}"}))

    v_df = val_parts[0]
    t_df = test_parts[0]
    for p in val_parts[1:]:
        v_df = v_df.merge(p, on=["qid", "candidate_id"], how="inner")
    for p in test_parts[1:]:
        t_df = t_df.merge(p, on=["qid", "candidate_id"], how="inner")
    v_df["score"] = v_df[[f"s_{s}" for s in SEEDS]].mean(axis=1)
    t_df["score"] = t_df[[f"s_{s}" for s in SEEDS]].mean(axis=1)

    va_pg = pg[pg["fold"] == "E"].merge(v_df[["qid", "candidate_id", "score", f"s_{SEEDS[0]}"]], on=["qid", "candidate_id"], how="inner")
    te_pg = pg[pg["fold"].isin(["T1", "T2"])].merge(t_df[["qid", "candidate_id", "score", f"s_{SEEDS[0]}"]], on=["qid", "candidate_id"], how="inner")
    assert len(va_pg) == len(v_df) and len(te_pg) == len(t_df), "Score join mismatch"

    # Compute seed 2026 baseline tie-neutral NDCG@10 parity check vs benchmark seeds.csv (matching protocol.py)
    s0_vals = []
    for _, g in te_pg.groupby("qid", sort=False):
        sc0 = g[f"s_{SEEDS[0]}"].to_numpy(np.float64)
        ys0 = g["y"].to_numpy(np.float64)
        ord0 = np.argsort(-sc0, kind="mergesort")
        sz = sc0[ord0]
        yp = ys0[ord0]
        # Replace each tied score block by its average relevance (protocol.py neutral tie-handling)
        y_avg = yp.copy()
        st = 0
        while st < len(sz):
            en = st + 1
            while en < len(sz) and sz[en] == sz[st]:
                en += 1
            if en - st > 1:
                y_avg[st:en] = yp[st:en].mean()
            st = en
        kk = min(10, len(y_avg))
        n_pos = int(g["n"].iloc[0])
        if n_pos <= 0 or kk == 0:
            s0_vals.append(0.0)
        else:
            disc = 1.0 / np.log2(np.arange(2, kk + 2))
            idcg = float(np.sum(disc[: min(kk, n_pos)]))
            s0_vals.append(float(np.sum(y_avg[:kk] * disc) / max(idcg, 1e-12)))
    s0_ndcg = float(np.mean(s0_vals))

    # Fit per-type calibrators strictly on val
    cals, cal_info = fit_type_calibrators(va_pg)
    va_pg["cal_score"] = apply_type_calibrators(va_pg, cals)
    te_pg["cal_score"] = apply_type_calibrators(te_pg, cals)

    val_pages = pack_pages(va_pg, "score")
    test_pages = pack_pages(te_pg, "score")
    for p in test_pages:
        p["cal_info"] = cal_info
    return val_pages, test_pages, s0_ndcg


def run_strategy(
    pages: List[Dict],
    strategy: str,
    lam: float = 0.1,
    q_video: int = 2,
    q_img: int = 5,
    beta: float = 0.0,
    gamma: float = 0.0,
) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
    n_pages = len(pages)
    keys = ["ndcg10", "mrr10", "video10", "dual_type_cov10", "tax1_cov10", "adj_dup10", "sat", "shortage", "is_mixed"]
    arrs = {k: np.empty(n_pages, dtype=np.float64) for k in keys}
    lat_ms = np.empty(n_pages, dtype=np.float64)

    for i, pg in enumerate(pages):
        base_ord = pg["base_order"]
        n = pg["n"]
        t0 = time.perf_counter()
        sat = True
        shortage = False

        if strategy == "Direct":
            perm = rerank_direct(base_ord)
        elif strategy == "MMR":
            rel = minmax_norm(pg["score"])
            sim = build_sim_matrix(pg["nt"], pg["t1"], pg["t2"])
            perm = rerank_mmr(base_ord, rel, sim, lam=lam, k=10)
        elif strategy == "FixedQuota":
            rel = minmax_norm(pg["score"])
            perm, sat, shortage = rerank_quota(base_ord, rel, pg["nt"], pg["t1"], q_video=q_video, q_img=q_img, k=10)
        elif strategy == "TypeCalib":
            perm = np.argsort(-pg["cal_score"], kind="mergesort").astype(np.int64)
            # Contract: keep original Direct tail past Top-10
            if n > 10:
                top10 = perm[:10]
                top_set = set(top10.tolist())
                tail = [idx for idx in base_ord.tolist() if idx not in top_set]
                perm = np.asarray(top10.tolist() + tail, dtype=np.int64)
        elif strategy == "Calib+FeasibleQuota+Scatter":
            cal_ord = np.argsort(-pg["cal_score"], kind="mergesort").astype(np.int64)
            rel_cal = minmax_norm(pg["cal_score"])
            perm, sat, shortage = rerank_quota(
                cal_ord,
                rel_cal,
                pg["nt"],
                pg["t1"],
                q_video=q_video,
                q_img=q_img,
                beta_scatter=beta,
                gamma_new_tax1=gamma,
                k=10,
            )
            if n > 10:
                top10 = perm[:10]
                top_set = set(top10.tolist())
                tail = [idx for idx in base_ord.tolist() if idx not in top_set]
                perm = np.asarray(top10.tolist() + tail, dtype=np.int64)
        else:
            raise ValueError(strategy)

        lat_ms[i] = (time.perf_counter() - t0) * 1000.0

        # Hard contract assertions: bijection + tail relative-order invariance
        assert len(perm) == n and len(set(perm.tolist())) == n, f"Bijection violation qid={pg['qid']}"
        if n > 10:
            top_set = set(perm[:10].tolist())
            expected_tail = [idx for idx in base_ord.tolist() if idx not in top_set]
            assert perm[10:].tolist() == expected_tail, f"Tail invariant violation {strategy} qid={pg['qid']}"

        m = page_metrics(pg["y"], pg["nt"], pg["t1"], perm, k=10, n_pos=pg.get("n_pos"))
        for mk, mv in m.items():
            arrs[mk][i] = mv
        arrs["sat"][i] = float(sat)
        arrs["shortage"][i] = float(shortage)
        arrs["is_mixed"][i] = float(pg["is_mixed"])

    timing = {"mean_ms": float(np.mean(lat_ms)), "p50_ms": float(np.median(lat_ms)), "p95_ms": float(np.percentile(lat_ms, 95))}
    return arrs, timing


def summarize_scope(arrs: Dict[str, np.ndarray], direct_arrs: Dict[str, np.ndarray], scope: str, reps: int) -> Dict:
    mask = (arrs["is_mixed"] == 1.0) if scope == "mixed" else np.ones(len(arrs["is_mixed"]), dtype=bool)
    out = {"n_pages": int(mask.sum())}
    for k in ("ndcg10", "mrr10", "video10", "dual_type_cov10", "tax1_cov10", "adj_dup10", "sat", "shortage"):
        out[f"{k}_mean"] = round(float(np.mean(arrs[k][mask])), 6)
    for k in ("ndcg10", "mrr10", "tax1_cov10", "adj_dup10"):
        out[f"{k}_boot_vs_direct"] = paired_bootstrap(arrs[k][mask], direct_arrs[k][mask], reps=reps)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default=str(OUT_ROOT))
    parser.add_argument("--reps", type=int, default=10000)
    parser.add_argument("--smoke", type=int, default=0)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds_csv = pd.read_csv(RUNS_ROOT / "benchmark/qilin-v1/reports/seeds.csv")

    all_rows = []
    pareto_rows = []
    meta_out = {}

    for scene in ("search", "rec"):
        print(f"\n========== E4 MIXED RANKING: {scene} ==========", flush=True)
        # First load B4 to derive scene natural quotas & tuned hyperparams from val
        b4_val, b4_test, b4_s0 = load_pages_and_predictions(scene, "B4")
        if args.smoke > 0:
            b4_val = b4_val[: args.smoke]
            b4_test = b4_test[: args.smoke]

        # Parity check vs benchmark seeds.csv
        ref_row = seeds_csv[(seeds_csv["scene"] == scene) & (seeds_csv["model"] == "B4") & (seeds_csv["seed"] == SEEDS[0])]
        if args.smoke == 0 and len(ref_row) == 1:
            ref_ndcg = float(ref_row["NDCG@10"].iloc[0])
            diff = abs(b4_s0 - ref_ndcg)
            assert diff <= 1e-6, f"{scene} B4-2026 parity fail: {b4_s0} vs {ref_ndcg} (diff={diff})"
            print(f"[PARITY OK] {scene} B4-2026 NDCG@10={b4_s0:.6f} vs seeds.csv={ref_ndcg:.6f}", flush=True)

        # Compute natural video ratio on val mixed pages
        v_mixed = [p for p in b4_val if p["is_mixed"] == 1]
        p_video_val = float(np.mean([np.mean(p["nt"] == 2) for p in v_mixed]))
        q_video = max(1, int(math.floor(10 * p_video_val * 0.8)))
        q_img = max(1, int(math.floor(10 * (1.0 - p_video_val) * 0.8)))
        print(f"[{scene}] val mixed={len(v_mixed)}/{len(b4_val)}, p_video={p_video_val:.3f} -> quota=(video>={q_video}, img>={q_img})", flush=True)

        # Tune MMR lambda and Calib+FeasibleQuota+Scatter (beta, gamma) strictly on val (B4)
        v_dir, _ = run_strategy(b4_val, "Direct")
        v_dir_m = v_dir["is_mixed"] == 1.0
        v_dir_ndcg = float(v_dir["ndcg10"][v_dir_m].mean())

        best_lam = 0.10
        best_mmr_score = -1e9
        for lam in (0.05, 0.10, 0.20, 0.30):
            va, _ = run_strategy(b4_val, "MMR", lam=lam)
            dn = float(va["ndcg10"][v_dir_m].mean() - v_dir_ndcg)
            div = float(va["tax1_cov10"][v_dir_m].mean() + 2.0 * va["dual_type_cov10"][v_dir_m].mean() - va["adj_dup10"][v_dir_m].mean())
            if dn >= -0.005 and div > best_mmr_score:
                best_mmr_score = div
                best_lam = lam

        best_bg = (0.05, 0.05)
        best_cfq_score = -1e9
        for beta, gamma in ((0.02, 0.02), (0.05, 0.05), (0.10, 0.05), (0.10, 0.10), (0.15, 0.10), (0.20, 0.15)):
            va, _ = run_strategy(b4_val, "Calib+FeasibleQuota+Scatter", q_video=q_video, q_img=q_img, beta=beta, gamma=gamma)
            dn = float(va["ndcg10"][v_dir_m].mean() - v_dir_ndcg)
            div = float(va["tax1_cov10"][v_dir_m].mean() + 2.0 * va["dual_type_cov10"][v_dir_m].mean() - 2.0 * va["adj_dup10"][v_dir_m].mean())
            if dn >= -0.005 and div > best_cfq_score:
                best_cfq_score = div
                best_bg = (beta, gamma)

        meta_out[scene] = {
            "p_video_val_mixed": round(p_video_val, 4),
            "q_video": q_video,
            "q_img": q_img,
            "selected_mmr_lam": best_lam,
            "selected_cfq_beta": best_bg[0],
            "selected_cfq_gamma": best_bg[1],
            "b4_cal_info": b4_test[0].get("cal_info") if b4_test else None,
        }
        print(f"[{scene}] Val-selected MMR lam={best_lam}, CFQ (beta,gamma)={best_bg}", flush=True)

        for ranker in ("B4", "MT", "G3-decoupled"):
            if ranker == "B4":
                _, te_pages = b4_val, b4_test
            else:
                _, te_pages, r_s0 = load_pages_and_predictions(scene, ranker)
                if args.smoke > 0:
                    te_pages = te_pages[: args.smoke]
                if ranker == "MT" and args.smoke == 0:
                    mr = seeds_csv[(seeds_csv["scene"] == scene) & (seeds_csv["model"] == "MT") & (seeds_csv["seed"] == SEEDS[0])]
                    if len(mr) == 1:
                        assert abs(r_s0 - float(mr["NDCG@10"].iloc[0])) <= 1e-6, f"{scene} MT-2026 parity fail"
                        print(f"[PARITY OK] {scene} MT-2026 NDCG@10={r_s0:.6f}", flush=True)

            d_arrs, d_lat = run_strategy(te_pages, "Direct")
            strategies = ["Direct", "MMR", "FixedQuota"]
            if ranker != "G3-decoupled":
                strategies += ["TypeCalib", "Calib+FeasibleQuota+Scatter"]
            else:
                strategies += ["FeasibleQuota+Scatter"]

            for strat in strategies:
                if strat == "Direct":
                    arrs, lat = d_arrs, d_lat
                elif strat == "MMR":
                    arrs, lat = run_strategy(te_pages, "MMR", lam=best_lam)
                elif strat == "FixedQuota":
                    arrs, lat = run_strategy(te_pages, "FixedQuota", q_video=q_video, q_img=q_img)
                elif strat == "TypeCalib":
                    arrs, lat = run_strategy(te_pages, "TypeCalib")
                elif strat in ("Calib+FeasibleQuota+Scatter", "FeasibleQuota+Scatter"):
                    arrs, lat = run_strategy(
                        te_pages,
                        "Calib+FeasibleQuota+Scatter",
                        q_video=q_video,
                        q_img=q_img,
                        beta=best_bg[0],
                        gamma=best_bg[1],
                    )
                for scope in ("mixed", "all"):
                    sm = summarize_scope(arrs, d_arrs, scope, args.reps if args.smoke == 0 else 200)
                    row = {
                        "scene": scene,
                        "ranker": ranker,
                        "strategy": strat,
                        "scope": scope,
                        "n_pages": sm["n_pages"],
                        "ndcg10": sm["ndcg10_mean"],
                        "mrr10": sm["mrr10_mean"],
                        "video10": sm["video10_mean"],
                        "dual_type_cov10": sm["dual_type_cov10_mean"],
                        "tax1_cov10": sm["tax1_cov10_mean"],
                        "adj_dup10": sm["adj_dup10_mean"],
                        "constraint_sat_rate": sm["sat_mean"],
                        "supply_shortage_rate": sm["shortage_mean"],
                        "delta_ndcg10": sm["ndcg10_boot_vs_direct"]["delta"],
                        "ndcg_ci_lo": sm["ndcg10_boot_vs_direct"]["low"],
                        "ndcg_ci_hi": sm["ndcg10_boot_vs_direct"]["high"],
                        "ndcg_p": sm["ndcg10_boot_vs_direct"]["p"],
                        "delta_tax1_cov10": sm["tax1_cov10_boot_vs_direct"]["delta"],
                        "delta_adj_dup10": sm["adj_dup10_boot_vs_direct"]["delta"],
                        "lat_mean_ms": round(lat["mean_ms"], 4),
                        "lat_p95_ms": round(lat["p95_ms"], 4),
                    }
                    all_rows.append(row)
                    if scope == "mixed":
                        print(
                            f"  [{scene} | {ranker} | {strat}] NDCG@10={row['ndcg10']:.5f} ({row['delta_ndcg10']:+.5f}, p={row['ndcg_p']:.4f}) "
                            f"Vid={row['video10']*100:.1f}% Dual={row['dual_type_cov10']*100:.1f}% "
                            f"Tax1={row['tax1_cov10']:.3f} AdjDup={row['adj_dup10']:.3f} P95={row['lat_p95_ms']:.3f}ms",
                            flush=True,
                        )

            # Exploratory Pareto curve on test for B4 (mixed pages only)
            if ranker == "B4":
                for lam in (0.05, 0.10, 0.20, 0.30):
                    pa, pl = run_strategy(te_pages, "MMR", lam=lam)
                    mm = pa["is_mixed"] == 1.0
                    pareto_rows.append({
                        "scene": scene, "family": "MMR", "param": f"lam={lam}",
                        "ndcg10": float(pa["ndcg10"][mm].mean()),
                        "delta_ndcg10": float((pa["ndcg10"][mm] - d_arrs["ndcg10"][mm]).mean()),
                        "tax1_cov10": float(pa["tax1_cov10"][mm].mean()),
                        "dual_type_cov10": float(pa["dual_type_cov10"][mm].mean()),
                        "adj_dup10": float(pa["adj_dup10"][mm].mean()),
                        "lat_p95_ms": round(pl["p95_ms"], 4),
                    })
                for beta, gamma in ((0.02, 0.02), (0.05, 0.05), (0.10, 0.05), (0.10, 0.10), (0.15, 0.10), (0.20, 0.15)):
                    pa, pl = run_strategy(te_pages, "Calib+FeasibleQuota+Scatter", q_video=q_video, q_img=q_img, beta=beta, gamma=gamma)
                    mm = pa["is_mixed"] == 1.0
                    pareto_rows.append({
                        "scene": scene, "family": "CFQ+Scatter", "param": f"b={beta},g={gamma}",
                        "ndcg10": float(pa["ndcg10"][mm].mean()),
                        "delta_ndcg10": float((pa["ndcg10"][mm] - d_arrs["ndcg10"][mm]).mean()),
                        "tax1_cov10": float(pa["tax1_cov10"][mm].mean()),
                        "dual_type_cov10": float(pa["dual_type_cov10"][mm].mean()),
                        "adj_dup10": float(pa["adj_dup10"][mm].mean()),
                        "lat_p95_ms": round(pl["p95_ms"], 4),
                    })

    res_df = pd.DataFrame(all_rows)
    par_df = pd.DataFrame(pareto_rows)
    res_df.to_csv(out_dir / "exp6_e4_summary.csv", index=False)
    par_df.to_csv(out_dir / "exp6_e4_pareto.csv", index=False)
    (out_dir / "exp6_e4_meta.json").write_text(json.dumps(meta_out, ensure_ascii=False, indent=2), encoding="utf-8")

    # Markdown report
    lines = ["# Exp 6 / E4：曝光内图文/视频混排（检验假设 H4）", ""]
    for scene in ("search", "rec"):
        m = meta_out[scene]
        lines += [
            f"## {scene.upper()}（val 自然视频率 `{m['p_video_val_mixed']*100:.1f}%`，可行配额 `video>={m['q_video']}, img>={m['q_img']}`，val 选型 `MMR λ={m['selected_mmr_lam']}`，`CFQ β={m['selected_cfq_beta']}, γ={m['selected_cfq_gamma']}`）",
            "",
            "| 重排器 | 策略 | 口径 (`n`) | `NDCG@10` | `ΔNDCG@10` (`95% CI`, `p`) | `MRR@10` | `Video@10` | `DualType@10` | `Tax1Cov@10` | `AdjDup@10 ↓` | 满足率 / 缺供率 | `P95 ms` |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        sub = res_df[(res_df["scene"] == scene) & (res_df["scope"] == "mixed")]
        for _, r in sub.iterrows():
            lines.append(
                f"| `{r['ranker']}` | `{r['strategy']}` | mixed (`{int(r['n_pages'])}`) | `{r['ndcg10']:.5f}` | "
                f"`{r['delta_ndcg10']:+.5f}` (`[{r['ndcg_ci_lo']:+.5f}, {r['ndcg_ci_hi']:+.5f}]`, `p={r['ndcg_p']:.4f}`) | "
                f"`{r['mrr10']:.5f}` | `{r['video10']*100:.1f}%` | `{r['dual_type_cov10']*100:.1f}%` | "
                f"`{r['tax1_cov10']:.3f}` | `{r['adj_dup10']:.3f}` | "
                f"`{r['constraint_sat_rate']*100:.1f}% / {r['supply_shortage_rate']*100:.1f}%` | `{r['lat_p95_ms']:.3f}` |"
            )
        lines.append("")
    (out_dir / "exp6_e4_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if args.smoke == 0:
        (out_dir / "exp6.done").touch()
    print(f"[Exp6 E4] DONE -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
