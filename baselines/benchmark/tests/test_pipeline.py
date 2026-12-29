"""Synthetic candidate pages, CPU only. No benchmark observations are read."""

import tempfile, unittest
from unittest.mock import patch
from types import SimpleNamespace
import compare
from compare import *
from protocol import Pages
from fit import restore
from trees import tree, tree_test


class EndToEnd(unittest.TestCase):
    def test_reports(self):
        with patch("trees.stage"), tempfile.TemporaryDirectory() as tmp, patch.object(
            compare, "OUT", Path(tmp)
        ):
            for scene in ["rec", "search"]:
                root = Path(tmp) / scene
                root.mkdir()
                rng = np.random.default_rng(51)
                frame = pd.DataFrame(
                    dict(
                        qid=np.repeat(np.arange(84), 3),
                        candidate_id=np.arange(252),
                        idx=np.tile([0, 1, 2], 84),
                        n=1,
                        y=np.tile([1, 0, 0], 84),
                        base=0.0,
                        note_type=1,
                        cover=1,
                        engage=1,
                        normalized=1,
                    )
                )
                d = SimpleNamespace(
                    scene=scene,
                    frame={"val": frame.iloc[120:180], "test": frame.iloc[180:]},
                    lengths=np.full(84, 3),
                    starts=np.arange(84) * 3,
                    train=np.arange(40),
                    val=np.arange(40, 60),
                    test=np.arange(60, 84),
                    df=frame,
                    hm=torch.ones((84, 10)),
                )
                d.pages = {k: Pages(f) for k, f in d.frame.items()}
                x = rng.normal(size=(252, 5))
                for seed in SEEDS:
                    tree(root, d, seed, x)
                    tree_test(root, d, seed, x)
                    for name in A + B:
                        p = folder(root, name, seed)
                        p.mkdir(parents=True)
                        for split, f in d.frame.items():
                            pred = f[["candidate_id", "qid"]].assign(
                                score=f.y + rng.normal(size=len(f)) * 0.5,
                                p_engage=0.2,
                                p_dwell=0.3,
                            )
                            pred.to_parquet(p / f"{split}.parquet", index=False)
                            if name in ORDERED and split == "test":
                                for i in [1001, 1002, 1003]:
                                    np.save(p / f"input-{i}.npy", pred.score.values)
                        save(p / "metrics.json", dict(elapsed=1))
                        save(p / "speed.json", dict(qps=1))
                plan = select(root, d)
                summarize(root, d, plan)
                (root / "complete").touch()
                finish()
            self.assertEqual(
                len(pd.read_csv(Path(tmp) / "reports/paired_bootstrap.csv")), 4
            )
