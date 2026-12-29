"""Recompute published means from the per-seed export, without training."""
import csv
from pathlib import Path
from statistics import mean, pstdev
from math import isclose

root = Path(__file__).resolve().parent / "results"


def read(name):
    with (root / (name + ".csv")).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def check():
    seeds = read("seeds")
    count = 0
    for scene in ("search", "rec"):
        for track in "AB":
            table = read(scene + "_" + track)
            for row in table:
                key = scene, track, row["model"]
                group = [s for s in seeds if (s["scene"], s["track"], s["model"]) == key]
                assert sorted(s["seed"] for s in group) == ["2026", "2027", "2028"], key
                for metric in ("NDCG@10", "MRR@10", "MAP@10", "MRR@100", "MAP@100", "std"):
                    values = [float(s["NDCG@10" if metric == "std" else metric]) for s in group]
                    value = pstdev(values) if metric == "std" else mean(values)
                    assert isclose(value, float(row[metric]), abs_tol=1e-12), (key, metric)
                count += len(group)
            top = max(table, key=lambda r: float(r["NDCG@10"]))
            print(scene, track, top["model"], *(round(float(top[k]), 6) for k in ("NDCG@10","MRR@10","MAP@10")))
    assert count == len(seeds)
    tests = sorted(read("paired_bootstrap"), key=lambda r: float(r["p"]))
    assert len(tests) == 4
    adjusted = 0
    for i, row in enumerate(tests):
        adjusted = max(adjusted, min(1, (len(tests)-i)*float(row["p"])))
        assert isclose(adjusted, float(row["holm"]), abs_tol=1e-12)
    print(f"{count} seed rows and 4 Holm adjustments verified")


if __name__ == "__main__":
    check()
