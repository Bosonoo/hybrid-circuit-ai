"""BLOCKSWAP checks on deliberately constructed arrays and the legacy board."""
from fractions import Fraction
from pathlib import Path
import sys
import unittest

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import blockswap_core as bc
import blockswap_grade as gs
import grover_cases as old


class TestBlock(unittest.TestCase):
    def test_one_at_a_time(self):
        for j, key in enumerate(bc.BLOCKS):
            u = bc.split(key)
            self.assertEqual(u[j*32:j*32+32], ("a" if key[0] == "v" else "b")*32)
            self.assertTrue(all(u[i*32] != u[j*32] for i in range(4) if j != i))
            v = u.translate(str.maketrans("ab", "ba"))[::32]
            self.assertEqual(v, ("baaa", "babb", "aaba", "bbba")[j])

    def test_balanced_grid(self):
        cells = sum(old.deck(), [])
        ab = np.array([[i-11, j-11] for i, j, _ in cells], dtype=float)
        a, b = ab.T
        obs = np.repeat(np.stack([a, b, a+b, a*b], axis=1), 32, axis=1)
        stat = bc.fractions(obs, cells)
        self.assertAlmostEqual(stat["v1"]["off"], 0.)
        self.assertAlmostEqual(stat["d1"]["off"], 0.)
        self.assertAlmostEqual(stat["v2"]["off"], .5)
        self.assertAlmostEqual(stat["d2"]["off"], 1.)
        self.assertEqual(stat, bc.fractions(obs[::-1], cells[::-1]))
        with self.assertRaises(ValueError):
            bc.fractions(obs*0., cells)
        with self.assertRaises(AssertionError):
            bc.fractions(obs, cells[1:]+cells[-1:])

    def test_nondisjoint_winners(self):
        # Three donors of target 3 and one of 4. Physical only on observation
        # 1. Single only on observation 2. Last has a matching donor label.
        l, r, t, labels = map(np.array, ([0, 0, 1, 1], [2, 2, 2, 2],
                                        [3, 3, 3, 4], [2, 4, 6, 3, 4]))
        preds = {n: np.array([3, 23, 3, 2]) for n in bc.BLOCKS}
        preds["v1"] = np.array([3, 23, 23, 4])
        preds = {"physical": np.array([3, 3, 1, 4]), **preds}
        tab, gains = gs.one_side(l, r, t, labels, labels, preds)
        self.assertEqual(gains["clean"], (1, Fraction(0)))
        self.assertEqual(gains["any"], (2, Fraction(1, 6)))
        for v in tab.values():
            self.assertEqual(v["both_only"], 1)
            self.assertEqual(v["any_single_only"], 1)
            self.assertEqual(v["v1_ties"], 2)

    def test_old_board_forward_and_reverse(self):
        import torch
        import blockswap_run as run
        run.tr.setup()
        torch.manual_seed(122)
        net = run.base.Small()
        cells = sum(old.deck(), [])
        xs = [torch.tensor([[i+1, 24+j, 47] for i, j, _ in group]) for group in old.deck()]
        stamp = run.ex.readout(net, xs, cells, run.gl.layout(cells))
        stamp["model"] = run.base.digest(net.state_dict())
        l = run.assess(net, xs, cells, stamp, False)
        r = run.assess(net, xs, cells, stamp, True)
        self.assertEqual(l, r)
        self.assertEqual(run.base.digest(net.state_dict()), stamp["model"])
        self.assertEqual(l["energy"]["d1"]["difference"], 0.)


if __name__ == "__main__":
    unittest.main()
