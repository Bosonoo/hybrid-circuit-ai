"""Verify the new layer-six path without using a checkpoint."""
from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parent))
from promptline_cell import Listen, combine, cell, torch
from cantilever_fit import create


class Signals(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(8731)
        self.p = cell.basis()
        self.x = torch.randn(1, 5, 136)
        self.m = torch.tensor([[True, True, True, False, False]])
        self.z = torch.randn(1, 5, 640)

    def test_inputs(self):
        views, ref = combine((self.x, None, self.m), self.z, self.p)
        self.assertTrue(torch.equal(views[0], self.x))
        self.assertFalse(ref[:, :, 39].any())
        self.assertTrue(torch.equal(ref[:, :, :39], self.x[:, :, :39]))
        self.assertEqual(views[1].size(-1), 96)
        self.assertFalse(views[1][:, 3:].any())
        self.z[:, 3:] += 9
        modified, _ = combine((self.x, None, self.m), self.z, self.p)
        self.assertTrue(torch.equal(views[1], modified[1]))
        with self.assertRaises(ValueError):
            combine((self.x, None, self.m), self.z[:, :3], self.p)

    def test_charge_once(self):
        net = create(1, "middlecov").eval()
        self.assertEqual(sum(x.numel() for x in net.parameters()), 7047)
        self.assertEqual(self.p.numel(), 61440)
        inp = self.x, None, self.m
        level = torch.randn(7, 1, 1, 640)
        read = Listen(net, self.p, 7, [1, 2, 3, 4, 5])
        with self.assertRaises(RuntimeError):
            read(inp)
        for item in level:
            read.capture(None, None, (item,))
        with self.assertRaises(RuntimeError):
            read.capture(None, None, (level[0],))
        actual = read(inp)
        read.capture(None, None, (level[-1],))
        self.assertFalse(read.incoming)
        from seesaw_cell import create as raw
        missing = Listen(raw(1, "middlecov"), self.p, 7, [1, 2, 3, 4, 5])
        for item in level:
            missing.capture(None, None, (item,))
        with self.assertRaises(AssertionError):
            missing(inp)
        with self.assertRaises(RuntimeError):
            read(inp)
        expected = net(combine(inp, torch.cat(list(level[1:-1]), 1), self.p)[0])
        for a, b in zip(actual, expected, strict=True):
            self.assertTrue(torch.equal(a, b))


if __name__ == "__main__":
    unittest.main()
