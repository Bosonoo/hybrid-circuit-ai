"""Behavioral controls on random parameters. No parent or test scores."""
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import writeback_train as t
import writeback_cell as cell


class Dynamics(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7523)
        self.core = t.base.Small()
        self.pen = cell.model(self.core, 2)
        self.x = torch.randint(1, 48, (32, 3))
        self.x[:, -1] = 47
        self.new = torch.randint(1, 48, (32, 3))
        self.new[:, -1] = 47
        self.new[::2, 0] = 0
        self.a = torch.arange(32) % 23 + 1
        self.old = self.core(self.x)[1]

    def test_marker(self):
        c, p, h = self.core, self.pen, self.old
        raw = cell.second(c, p, h, self.x[:, -1], self.a, self.new)
        ref = cell.second(c, p, h, self.x[:, -1], self.a, self.new, dry=True)
        self.assertTrue(torch.equal(raw, ref))
        joined = torch.cat((self.a[:, None], self.new), dim=1)
        parent = c(joined, h)[0]
        self.assertTrue(torch.equal(raw[1::2], parent[1::2]))
        self.assertFalse(torch.allclose(raw[::2], parent[::2]))

    def test_serial(self):
        c, p, h = self.core, self.pen, self.old
        with torch.no_grad():
            p.send.weight.normal_(0., .25)
        field = cell.write(c, p, self.x[:, -1], self.a)[0]
        faster = cell.second(c, p, h, self.x[:, -1], self.a, self.new)
        tail, value = cell.commit(c, p, h, self.x[:, -1], self.a)
        slower = cell.follow(c, p, tail, value, self.new)
        torch.testing.assert_close(value, field, rtol=0, atol=0)
        torch.testing.assert_close(faster, slower, rtol=1.e-5, atol=1.e-5)
        self.assertTrue(torch.equal(faster.argmax(-1), slower.argmax(-1)))
        x = cell.drive(c, torch.cat((self.a[:, None], self.new), dim=1))
        before = t.base.digest(h)
        now = h
        for tick in range(4):
            u = x[:, tick:tick+1]
            z, now = cell.advance(c, now, u+p(p.contact(u), field))
        self.assertEqual(before, t.base.digest(h))
        torch.testing.assert_close(z, faster, rtol=1.e-5, atol=1.e-5)
        self.assertTrue(torch.equal(z.argmax(-1), faster.argmax(-1)))
        for g1, g2 in zip(torch.autograd.grad(faster.square().sum(), tuple(p.parameters())),
                          torch.autograd.grad(z.square().sum(), tuple(p.parameters())), strict=True):
            torch.testing.assert_close(g1, g2, rtol=.0001, atol=1.e-5)

    def test_tie(self):
        score = torch.tensor([[1., 1.], [0., 1.], [0., 1.e-7]])
        sent, offered, _ = cell.verdict(score)
        self.assertEqual(sent.tolist(), [0, 1, 1])
        self.assertEqual(offered.tolist(), [-1, 1, -1])

    def test_unique_first_input(self):
        a = self.a
        v = cell.write(self.core, self.pen, self.x[:, -1], a)[0]
        self.assertTrue(torch.equal(v[:9], v[23:]))
        self.assertEqual(len(torch.unique(v, dim=0)), 23)


if __name__ == "__main__":
    t.setup()
    unittest.main()
