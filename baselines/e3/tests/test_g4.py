import unittest
import numpy as np
from g4_pairs import preference, utility, pair


class TestG4(unittest.TestCase):
    def test_pairs(self):
        p = dict(qid=1, pid=[2, 2, 3], up=[0, 1, 2])
        y = [[0, 0, np.nan], [1, 0, 0.3], [1, 1, 0.8]]
        self.assertEqual(preference(p, y, "A")[0], (1, 2, 0))
        self.assertEqual(preference(p, y, "B")[0], (2, 1, 0))
        self.assertIsNone(preference(p, np.zeros((3, 3)), "B"))
        self.assertTrue(np.allclose(utility([[1, np.nan, np.nan]])[2], [1, 0, 0]))

        class Mock:
            eos_token_id = 99

            def build(self, *args):
                return [1], None

            def encode(self, s, **kwargs):
                return list(map(ord, s))

        m = Mock()
        m.tok = m
        _, answers = pair(p, y, "B", None, m)
        self.assertNotEqual(*answers)
        self.assertEqual(answers[0][-1], 99)

    def test_short_schedule(self):
        from train_g4 import learning_rate

        self.assertAlmostEqual(learning_rate(0, 1323), 5e-6 / 67, places=18)
        self.assertEqual(learning_rate(66, 1323), 5e-6)
        for i in [99, 199, 399]:
            expected = 2.5e-6 * (1 + np.cos(np.pi * (i - 67) / 1256))
            self.assertAlmostEqual(learning_rate(i, 1323), expected, places=15)
            self.assertGreater(learning_rate(i, 1323), learning_rate(i, 400))

    def test_short_select(self):
        from train_g4 import select_step

        self.assertEqual(select_step({400: 0.54, 200: 0.54, 100: 0.53}), 200)
        for values in [{100: 0.52}, {100: 0.54, 200: np.nan, 400: 0.53}]:
            with self.assertRaises(ValueError):
                select_step(values)

    def test_short_resume(self):
        from train_g4 import restore_step, OUT, SHORT_OUT
        from tempfile import TemporaryDirectory
        from pathlib import Path

        self.assertNotEqual(OUT, SHORT_OUT)
        with TemporaryDirectory() as t:
            d = Path(t)
            with self.assertRaises(ValueError):
                restore_step(d, 350)
            for k in [100, 200, 400]:
                with self.assertRaises(RuntimeError):
                    restore_step(d, k)
                a = d / f"step-{k:04}" / "adapter"
                a.mkdir(parents=True)
                (a / "adapter_model.safetensors").touch()
                self.assertEqual(restore_step(d, k), k)
                if k == 200:
                    self.assertEqual(restore_step(d, 300), 300)
