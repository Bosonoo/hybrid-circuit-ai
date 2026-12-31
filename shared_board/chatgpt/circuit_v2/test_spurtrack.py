"""SPURTRACK structural tests. No learned answers or numerical weights loaded."""
import sys
from pathlib import Path
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import spurtrack as s
import spurtrack_count as count
import spurtrack_history as past
import spurtrack_export as report

v = s.lessons.v


class Check(unittest.TestCase):
    def test_workload(self):
        self.assertEqual(s.ORDER, [(1, "agree"), (1, "vary"), (2, "vary"), (2, "agree"),
                                   (3, "agree"), (3, "vary")])
        for i in (1, 2, 3):
            plan = list(s.lessons.layout(i))
            self.assertEqual(len(plan), 1024)
            self.assertEqual(sum(x[2][-1] for x in plan), 341)
            self.assertEqual(v.c.hashdata(plan), s.DIGESTS["selection"][i-1])
            for a in s.ARMS:
                x = s.Input(a)
                self.assertEqual(x.COURSES[i-1], s.PINS[a][i-1])
                self.assertNotEqual(x.COURSES[i-1], s.base.PINS["named"][i-1])

    def test_redirect(self):
        pair = s.o.cases()
        self.assertEqual(pair, list(count.MAIN))
        ids = lambda text: [200+ord(t) for t in text]
        held = s.o.t.seats()[2]
        self.assertEqual(list(held), list(count.c.HELD))
        self.assertEqual(s.o.BRANCH[0], "first")
        self.assertTrue({"first", "live", "there", "take"} <= set(s.o.BRANCH))
        for n, q in enumerate(s.stated(ids, pair)):
            leg = held[pair[n ^ 1][1]]
            self.assertEqual(q, s.o.prompt(ids, s.o.named(*leg[:2])))
            self.assertNotEqual(q, s.o.prompt(ids, s.o.named(*held[pair[n][1]][:2])))

    def test_unequal(self):
        ids = lambda text: [200+ord(t) for t in text]
        u = [("J", "L"), ("K", "A"), ("D", "")]
        w = [("Longer", "R"), ("M", "B"), ("D", "")]
        sample = np.asarray([v.c.packet(x, ids)[:3] for x in (u, w)]).transpose(1, 0, 2).copy()
        pivot = s.lessons.splice(sample[:, None], 0, 0, (1,), (1,))
        self.assertNotEqual(*pivot)
        for slot, (a, b) in enumerate(((u, w), (w, u))):
            self.assertTrue(np.array_equal(sample[:, slot], v.c.packet((a[0], b[1], a[2]), ids)[:3]))
        with self.assertRaises(AssertionError):
            s.lessons.splice(sample[:, None], 0, 0, (0,), (1,))

    def test_frozen_export(self):
        # Use OLD public endpoints to check the old grader and reducer without new fits.
        tab = {k: count.r.rows(k, "milepost") for k in past.old.TABLE}
        tr = past.old.derive(tab)["transfer"]
        self.assertEqual([{k: str(v) for k, v in row.items()} for row in tr],
                         count.r.rows("transfer", "milepost"))
        self.assertEqual(len(tr), 6)
        self.assertIs(report.old.o, s.o)

    def test_install_once(self):
        # Isolate the pre-existing writer installation from the tests above.
        import subprocess
        subprocess.run([sys.executable, "-I", "-B", str(Path(__file__).resolve()), "install"], check=True)


if __name__ == "__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    if sys.argv[1:] == ["install"]:
        src = s.Input("agree")
        t, reader = s.install(src)
        assert src is t.sources is reader.sources
        assert s.base.o.batch is s.batch and s.o.batch is not s.batch
        for q in t.scripts(), reader.scripts():
            assert all(len(q[k]) == 64 for k in ("milepost", "spurtrack", "spurtrack_cases"))
    else:
        unittest.main()
