"""Check author artifacts separately from models adapted to the common protocol."""

import argparse, json, hashlib, csv
from pathlib import Path

REV = "e76530d6bfca57d7b65575dc80187ca7a01caaa0"


def audit(src, out):
    out.mkdir(exist_ok=True, parents=True)
    data = src / "dataset"
    required = [
        "Multimodal_train.parquet",
        "Multimodal_test.parquet",
        "multimodal_train_modal_index.json",
        "multimodal_test_modal_index.json",
        "Multimodal_labels_ctr_sorted.csv",
    ]
    missing = [
        f for f in required if not (data / "ProcessedDataset/MultiModal" / f).is_file()
    ]
    found = {}
    counts = {}
    keys = set()
    expected = json.loads(Path(__file__).with_name("teacher_hashes.json").read_text())
    for modal in ["text", "figure"]:
        name = modal + "_predictions.json"
        file = next(
            (
                data / f / name
                for f in ["uptream_scores", "upstream_scores"]
                if (data / f / name).is_file()
            ),
            None,
        )
        if not file:
            missing.append(name)
            continue
        raw = file.read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected[name]:
            missing.append("verified " + name)
            continue
        obj = json.loads(raw)
        keys.update(obj)
        found[modal] = obj
        counts[modal] = dict(requests=len(obj), pairs=sum(map(len, obj.values())))
    status = dict(
        revision=REV,
        source=str(src),
        missing=missing,
        teachers=counts,
        unique_keys=len(keys),
        status="blocked" if missing else "requires_mapping_audit",
        paper_epochs=30,
        public_epochs=16,
        public_prefix=1000,
    )
    if len(found) == 2:
        status["joint_keys"] = len(set(found["text"]) & set(found["figure"]))
        status["key_note_overlap"] = sum(
            len(set(v) & set(found["figure"].get(k, {})))
            for k, v in found["text"].items()
        )
    (out / "audit.json").write_text(json.dumps(status, indent=2))
    with (out / "reproduction.csv").open("w") as file:
        w = csv.writer(file)
        w.writerow(
            ["source", "model", "MRR@10", "MAP@10", "NDCG_paper", "NDCG@10", "status"]
        )
        for name, a, b, c in [
            ("SFT", 0.6664, 0.5180, 0.4693),
            ("SMAR-10", 0.6702, 0.5218, 0.4756),
            ("SMAR-30", 0.6738, 0.5203, 0.4722),
        ]:
            w.writerow(
                ["arXiv:2510.16803 Table 1", name, a, b, c, "", "reference only"]
            )
        for name in ["SFT", "SMAR-10", "SMAR-30", "Ours"]:
            w.writerow(["independent", name, "", "", "", "", status["status"]])
    print(json.dumps(status))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("src", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    audit(args.src, args.out)
