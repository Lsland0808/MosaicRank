import unittest, tempfile
from data import *
from network import Model
from losses import loss, pairloss
from history import past
from tree_oof import temporal, standard
from fusion import choose, merge
from results import paired
from phase_train import restore


class Checks(unittest.TestCase):
    def test_loss(self):
        m = torch.tensor([[False, False, True], [False, False, True]])
        z = torch.tensor([[1.0, -1.0, 123.0], [1.0, 2.0, 3.0]], requires_grad=True)
        t = torch.zeros(2, 3, 5)
        t[0, 0, 1] = 1
        t[..., 2:] = torch.nan
        for i in range(1, 7):
            v = loss("S-D" + str(i), z, torch.zeros(2, 3, 2), t, m)
            v.backward()
            self.assertTrue(torch.isfinite(v))
            self.assertEqual(z.grad[0, 2], 0)
        self.assertEqual(pairloss(z, torch.zeros_like(z), m, True), 0)

    def test_history(self):
        x = torch.randn(2, 3, 64)
        for i in range(1, 5):
            model = Model(4, "R-B" + str(i))
            u = model.interest(
                x, torch.randn(2, 10, 3584), torch.zeros(2, 10, dtype=torch.bool)
            )
            self.assertEqual(u.abs().sum(), 0)
            z, _ = model(
                torch.randn(2, 3, 4),
                torch.zeros(2, 3, 3584),
                torch.zeros(2, 3, dtype=torch.bool),
                torch.zeros(2, 3),
                (torch.zeros(2, 10, 3584), torch.zeros(2, 10, dtype=torch.bool)),
            )
            self.assertTrue(torch.isfinite(z).all())

    def test_time(self):
        d = pd.DataFrame(
            dict(
                qid=[1, 2, 3],
                user=1,
                idx=0,
                end=[2, 4, 6],
                start=[1, 3, 4],
                pid=[1, 2, 3],
                fold=list("BBC"),
                n=1,
                y=1,
            )
        )
        self.assertEqual(past(d, d)[2, :2].tolist(), [1, -1])
        self.assertEqual(temporal(d, "C")[0].tolist(), [True, False, False])
        with self.assertRaises(ValueError):
            temporal(d.assign(end=5), "C")

    def test_fusion(self):
        d = pd.DataFrame(
            dict(qid=[1, 1, 2, 2], idx=[0, 1, 0, 1], pid=1, y=[1, 0, 1, 0], n=1)
        )
        x = np.array([1.0, 0.0, 2.0, 0.0])
        for rr in [True, False]:
            w = choose(d, x, -x, rr)
            self.assertAlmostEqual(score(d, merge(d, x, -x, w))["NDCG@10"].mean(), 1.0)
        self.assertTrue((standard(d, x * 0) == 0).all())

    def test_stats(self):
        a = paired(dict(a=np.ones(12), b=np.zeros(12)))
        self.assertEqual(a.positive.tolist(), [True, False])

    def test_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "c.json"
            freeze(path, dict(seed=1))
            with self.assertRaises(ValueError):
                freeze(path, dict(seed=2))
            if torch.cuda.is_available():
                net = torch.nn.Linear(2, 1).cuda()
                opt = torch.optim.AdamW(net.parameters())
                ck = Path(tmp) / "last.pt"
                save(
                    ck,
                    dict(
                        model=net.state_dict(),
                        opt=opt.state_dict(),
                        cpu=torch.get_rng_state(),
                        gpu=torch.cuda.get_rng_state(),
                    ),
                )
                a = torch.rand(2, device="cuda")
                restore(ck, net, opt)
                self.assertTrue(torch.equal(a, torch.rand(2, device="cuda")))
