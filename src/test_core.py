"""Data-free tests covering the public Python and C++ entry points."""

import unittest

import numpy as np
import torch

from check import balance_fit
from deploy import choose, inputs
from env import play
from network import BMDQN, reward
from traces import canonical, scenario
from train import pack


class Core(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(2025)
        torch.set_num_threads(1)
        self.net = BMDQN().double().eval()

    def test_capacity_and_release(self):
        # A release before the corresponding placement must be ignored.
        tr = np.array(
            [[80, 64, 128, 1], [1, 64, 128, 0], [1, 64, 128, 1]]
            + [[i, 64, 128, 0] for i in range(2, 9)],
            dtype="i",
        )
        for method in [0, 3, self.net.export()]:
            result = play(tr, [0], 5, method)[0]
            self.assertEqual(tuple(result), (6, 8, 320, 640, 64, 128))

    def test_canonical_spanning_index(self):
        f, _ = inputs([[40, 90]] * 10, 4, 16)
        self.assertEqual(np.flatnonzero(f[:, 0]).tolist(), [0, 2, 4, 6, 8])
        self.assertEqual(choose(self.net, [[40, 90], [0, 0]] * 5, 4, 16), -1)
        self.assertGreaterEqual(choose(self.net, [[40, 90], [0, 0]] * 5, 4, 8), 0)

    def test_baseline_tie(self):
        self.assertEqual(
            balance_fit(2, 4, np.full((5, 2), 40), np.full((5, 2), 90), 5), 0
        )

    def test_full_q_and_native(self):
        tr = np.array(
            [[i, *[(1, 1), (2, 4), (4, 16), (8, 32)][i % 4], 0] for i in range(50)],
            dtype="i",
        )
        _, a, x, g = play(tr, [0], 10, self.net.export(), True)
        with torch.no_grad():
            q = self.net(torch.from_numpy(x).double(), torch.from_numpy(g).double())
        np.testing.assert_array_equal(q.argmax(1).numpy(), a)

    def test_rewards_and_returns(self):
        f, _g = inputs([[39, 88], [40, 90]] * 5, 1, 2)
        self.assertGreater(reward(f[None], np.array([1]), "plain")[0], 1)
        _, _, _, r, _, discount = pack(None, None, np.zeros(3), np.ones(3), 2)
        np.testing.assert_allclose(r, [1.95, 1.95, 1.0])
        np.testing.assert_allclose(discount, [0.95**2, 0.0, 0.0])

    def test_synthetic_identity(self):
        tr = np.zeros((10300, 4), dtype="i")
        tr[:, 0] = np.arange(len(tr))
        tr[:, 1:3] = [1, 2]
        tr[-1] = [10128, 1, 2, 1]
        seg = scenario(tr, "train", "burst_128_1")
        np.testing.assert_array_equal(seg[:, [0, 3]], tr[10000:, [0, 3]])
        self.assertEqual(seg[-1].tolist(), [10128, 64, 128, 1])
        self.assertEqual(seg[128].tolist(), [10128, 64, 128, 0])
        np.testing.assert_array_equal(scenario(tr, "train", "raw"), tr[10000:])

    def test_reject_bad_data(self):
        self.assertRaises(ValueError, canonical, b"invalid")

    def test_mask_and_ablation(self):
        f, g = inputs([[0, 0], [40, 90]] * 5, 1, 2)
        x = torch.from_numpy(f[None]).double()
        y = torch.from_numpy(g[None]).double()
        self.assertTrue(self.net(x, y)[0, 0].isneginf())
        q = BMDQN(unmasked=True).double().eval()(x, y)
        self.assertTrue(q[0, :10].isfinite().all())
        self.assertTrue(q[0, 10:].isneginf().all())
        self.assertEqual(reward(f[None], np.array([1]), "no_br")[0], 1.0)

    def test_uniform_random_spanning(self):
        tr = np.array([[1, 64, 128, 0]], dtype="i")
        picks = {int(play(tr, [0], 5, 5, True, seed=s)[1][0]) for s in range(1, 101)}
        self.assertEqual(picks, {0, 2, 4, 6, 8})
