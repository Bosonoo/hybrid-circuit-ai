"""Synthetic, disjoint SPLITINK tests. No fit, historical data or measured trial."""
from pathlib import Path
import sys
import unittest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import splitink_exam as e

# Two trivial dummy cards outside the course. No model is trained here.
FAKE = ((1, 1, 1, 1, 1), (2, 2, 2, 1, 2))


class Calculation(unittest.TestCase):
    @torch.no_grad()
    def test_roundtrip(self):
        torch.manual_seed(515)
        core = e.base.Small().eval()
        pen = e.cell.model(core, 1).eval()
        for initial in (True, False):
            if not initial:
                pen.send.weight.copy_(.1*torch.eye(32))
            receipts = []
            for reverse in (False, True):
                q = e.inputs(e.c.order(FAKE, reverse))
                x = e.collect(core, pen, *q, reverse, initial, lambda: None)
                receipts.append(e.score(FAKE, x, reverse))
            self.assertEqual(receipts[0], receipts[1])
            if initial:
                self.assertEqual(receipts[0]["largest"], 0.)
            for row in receipts[0]["items"]:
                self.assertEqual(len(row["paths"]), 30)
                m = row["margin"]
                self.assertLessEqual(abs(m[8]-m[1]-m[4]+m[0]), 2)

    def test_freezing_after_a_parent_replay(self):
        torch.manual_seed(101)
        core = e.base.Small()
        for p in core.parameters():
            p.grad = torch.ones_like(p)
        state = e.base.digest(core.state_dict())
        e.train.freeze(core)
        self.assertEqual(e.base.digest(core.state_dict()), state)
        self.assertTrue(all(p.grad is None for p in core.parameters()))
        self.assertTrue(all(not p.requires_grad for p in core.parameters()))

    def test_precision(self):
        x = torch.tensor([2.**24])
        y = torch.ones_like(x)
        self.assertEqual(float(e.additive(x, y, x)[0]), 1.)
        self.assertEqual(float((x+y-x)[0]), 0.)


if __name__ == "__main__":
    e.tr.setup()
    unittest.main()
