import unittest, itertools
from protocol import *


def example(y):
    return Pages(
        pd.DataFrame(
            dict(
                qid=1,
                idx=np.arange(len(y)),
                candidate_id=np.arange(len(y)),
                y=y,
                n=sum(y),
            )
        )
    )


class Protocol(unittest.TestCase):
    def test_exact(self):
        for n in range(1, 8):
            y = np.arange(n) % 2
            p = example(y)
            got = p.evaluate(np.zeros(n)).values[0, :5].astype(float)
            a = np.array(list(itertools.permutations(y)))
            r = np.arange(1, n + 1)
            rr = np.max(a / r, 1)
            ap = (a * a.cumsum(1) / r).sum(1) / max(1, y.sum())
            expected = np.array(
                [(a * p.discount).sum(1) / p.ideal, rr, ap, rr, ap]
            ).mean(1)
            np.testing.assert_allclose(got, expected)

    def test_cutoff(self):
        p = example([0] * 9 + [1, 0, 0])
        z = np.r_[np.arange(10, 1, -1), [1] * 3]
        got = p.evaluate(z)
        self.assertAlmostEqual(got["MRR@10"].iloc[0], 1 / 30)
        self.assertAlmostEqual(got["MAP@100"].iloc[0], (1 / 10 + 1 / 11 + 1 / 12) / 3)
        self.assertAlmostEqual(p.ndcg(z)[0], 1 / np.log2(11) / 3)
        with self.assertRaises(ValueError):
            p.ndcg(z[:-1])

    def test_mixed(self):
        p = example([0, 1, 1, 0, 1])
        z = np.array([3, 2, 2, 2, 1])
        vals = [
            p.evaluate(np.r_[5, i, 0]).values[0, :5].astype(float)
            for i in itertools.permutations([2, 3, 4])
        ]
        np.testing.assert_allclose(
            p.evaluate(z).values[0, :5].astype(float), np.mean(vals, 0)
        )

    def test_time(self):
        from inputs import recent

        raw = pd.DataFrame(
            dict(
                qid=[1, 2, 3],
                pid=[2, 2, 3],
                user=1,
                start=[1, 2, 4],
                end=[2, 4, 5],
                y=1,
            )
        )
        h, a = recent(raw, raw)
        assert h[1, 0] == -1 and h[2, 0] == 2 and a[2, 0] == 2
