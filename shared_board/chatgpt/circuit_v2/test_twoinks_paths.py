"""Independent recomputation of all cuts on random parameters only."""
import sys
from pathlib import Path
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parent))
import twoinks_run as run
from twoinks_run import cell, torch, base, tr


class Test(unittest.TestCase):
    def test_sides(self):
        torch.manual_seed(715)
        core = base.Small()
        pen = cell.model(core, 1)
        with torch.no_grad():
            pen.send.weight.normal_(0., .2)
        prompt = torch.randint(1, 48, (32, 3))
        marker = prompt[:, 2].fill_(47)
        _, state = core(prompt)
        req = torch.randint(1, 48, (32, 3))
        req[:, 2] = 47
        req[::2, 0] = 0
        sender = torch.arange(32) % 23 + 1
        donor = sender.flip(0)
        own, other = [run.sources(core, pen, marker, d) for d in (sender, donor)]
        for k in range(8):
            e, w, l = run.choose(own, other, k)
            after = cell.advance(core, state, e+w)[1]
            actual = cell.follow(core, pen, after, l, req)
            # Rebuild the entire input using a second implementation.
            ts = [donor if k & b else sender for b in (1, 2, 4)]
            def contents(token):
                v = pen.contact(cell.drive(core, token))
                return pen.write(pen.contact(cell.drive(core, marker)), v)
            x = cell.drive(core, ts[0][:, None])
            y = cell.drive(core, req)
            f = pen.contact(cell.drive(core, ts[1][:, None]))
            early = x + pen(f, contents(ts[1]))
            late = y + pen(pen.contact(y), contents(ts[2]))
            expected = cell.advance(core, state, torch.cat((early, late), dim=1))[0]
            torch.testing.assert_close(expected, actual, rtol=2.e-5, atol=2.e-5)
            if k in (0, 7):
                answer = ts[0]
                local, value = cell.commit(core, pen, state, marker, answer)
                self.assertEqual(base.digest(after), base.digest(local))
                self.assertTrue(torch.equal(value, l))


if __name__ == "__main__":
    tr.setup()
    unittest.main()
