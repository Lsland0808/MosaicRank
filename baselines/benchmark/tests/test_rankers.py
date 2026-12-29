import unittest
from inputs import *
from rankers import Ranker, A, B, SUPPORT
from personalization import objective


class Smoke(unittest.TestCase):
    def test_models(self):
        torch.set_num_threads(1)
        batch = (
            torch.randn(2, 4, 8),
            torch.randn(2, 4, 768),
            torch.randn(2, 4, 3584),
            torch.zeros(2, 4, dtype=torch.bool),
            torch.zeros(2, 4),
            torch.tensor([[0, 0, 0, 1], [0, 0, 0, 0]], dtype=torch.bool),
        )
        hist = (
            torch.randn(2, 10, 768),
            torch.randn(2, 10, 3584),
            torch.zeros(2, 10, dtype=torch.bool),
            torch.zeros(2, 10, dtype=torch.bool),
            torch.ones(2, 10),
        )
        target = torch.zeros(2, 4, 5)
        target[:, 0, 1] = 1
        for name in A + B + SUPPORT:
            model = Ranker(8, name).eval()
            if name == "PRM":
                model.interact.pretrained = Ranker(8, "User")
            z, a = model(*batch, hist)
            loss = objective(
                name, "rec", z, a, target, batch[-1], batch[3], torch.zeros(2, 4, 2)
            )
            loss.backward()
            assert torch.isfinite(loss) and all(
                torch.isfinite(p.grad).all()
                for p in model.parameters()
                if p.grad is not None
            ), name
            if name == "SetRank":
                ix = [2, 0, 1, 3]
                torch.testing.assert_close(
                    z[:, ix],
                    model(*(x[:, ix] for x in batch), hist)[0],
                    atol=1e-5,
                    rtol=0,
                )
