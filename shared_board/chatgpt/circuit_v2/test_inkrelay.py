"""Independent synthetic checks of the finite alphabet examiner, no fitting."""
import unittest
import sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import inkrelay_count as s
import inkrelay_export as io
import inkrelay_run as x


def tables():
    """Scripted negative example. Explicit input wins, trace ignores every donor.

    This tests scoring only. No writer outputs are consulted.
    """
    tag = dict(seed=2, arm="implied")
    trials = []
    letters = list(range(54, 77))
    empty = "e" * 64
    log = dict(**tag, exam=empty, repeat=empty, proof=empty, writer=empty,
               control=empty, code=empty, calibration=empty,
               replay=1, peak=32, maximum=40, slower=3., seconds=5., ticks=61)
    histories = []
    controls = []
    for j, (a, b) in enumerate(x.o.cases()):
        start, _, m = s.ROUTES[2][a]
        _, service, end = s.ROUTES[2][b]
        h = dict(**tag, j=j, first_i=a, next_i=b, start=start, middle=m, end=end, record=empty,
                 first=m, there=0, live=end, echo=end, separate=end)
        histories.append(h)
        old = [0 if k == "there" else end for k, _, _ in s.OLD]
        controls.append(dict(**tag, j=j, source=empty, same=1, codes=s.encode(old)))
        tape = []
        for ch, d in x.TASKS:
            v = 0
            if ch in ("text", "clear", "cold"):
                v = s.DEST[d, service]
            if ch == "conflict":
                v = end
            tape.append([letters[v], 0, letters[v], 0, 3, 0])
        trials.extend(io.sample(log, dict(outputs=tape), h, letters))
    oldlog = dict(**tag, writer=empty, proof=empty, contacts=empty, distinct=253)
    decisions = dict(**tag, identical=270, valid=270, common=0)
    log["anchors"] = 270 * 13
    log["release"] = s.stamp([[str(v) for v in r.values()] for r in trials])
    return log, trials, histories, controls, oldlog, decisions


class Recounts(unittest.TestCase):
    def test_capacity_and_prerequisites(self):
        out = defaultdict(list)
        s.derive(*tables(), out)
        decision, = out["decisions"]
        self.assertEqual(decision["primary"], 1)
        self.assertEqual(decision["contrast"], 0)
        self.assertEqual(decision["trace"], 270)
        self.assertEqual(decision["trace_bound"], 270)
        self.assertEqual(decision["clear"], 6210)
        for row in out["summary"]:
            if row["channel"] == "conflict":
                self.assertEqual(row["direct"], 6210)
                self.assertEqual(row["common"], -1)
            elif row["channel"] == "trace":
                self.assertEqual(row["common"], 270)
                self.assertEqual(row["local"], 270)
            elif row["channel"] == "cold":
                self.assertEqual(row["common"], 6210)
                self.assertEqual(row["oracle_pairs"], 135)
        self.assertEqual(len(out["changes"]), 3 * 21)
        self.assertEqual(len(out["per_case"]), 3 * 7 * 270)

    def test_anchor_mismatch(self):
        m = tables()
        m[2][2]["there"] = 1
        with self.assertRaises(AssertionError):
            s.derive(*m, defaultdict(list))

    def test_changes_detected(self):
        m = tables()
        m[1][83]["unmasked"] = "z" * 23
        with self.assertRaises(AssertionError):
            s.derive(*m, defaultdict(list))

    def test_masks(self):
        self.assertEqual(s.unmask(39, 0, [39]), 0)
        self.assertEqual(s.unmask(66, 0, [39]), -1)
        self.assertEqual(s.unmask(3, 0, [39]), -2)
        self.assertEqual(s.unmask(3, 1, [39]), -3)
        letters = list(range(35, 58))
        trace = [[k, int(k in (7, 39)), 35, 0, 3, 0] for k in range(200, 200 + len(x.TASKS))]
        sample = io.sample(dict(seed=1, arm="named"), dict(outputs=trace), dict(j=0, record="0"*64), letters)
        obs = s.options(sample, dict(record="0"*64), dict(source="0"*64))
        self.assertEqual(obs["conflict"]["identity"][-1], 160)
        self.assertEqual(s.decode(s.encode(list(range(-3, 23))), 26), list(range(-3, 23)))

    def test_thresholds(self):
        pos = [253, 270, 270, 1242, 4968, 4968]
        self.assertEqual(s.primary(*pos), 1)
        for k, diff in enumerate((-1, -1, -1, 1, -1, -1)):
            trial = pos.copy()
            trial[k] += diff
            self.assertEqual(s.primary(*trial), 0)
        self.assertEqual(s.primary(253, 0, 0, 1242, 6210, 6210), 0)

    def test_scripted_traversals(self):
        """No network and no old answers. Synthetic clock for equality controls."""
        import torch
        from unittest.mock import patch
        from seafold_read import freeze
        contacts = torch.zeros(23, 128)
        contacts[range(23), range(23)] = 1
        mean = contacts.mean(0)
        live = torch.zeros(12, 28197)
        live[:, x.VALUE] = contacts[:12]
        block = x.o.cases()[:12]
        letters = list(range(54, 77))
        def word(k):
            return [letters[k], 0, letters[k], 0, 3, 0]

        def fabricated(clock, mask, qs, state=None):
            if state is None and all(q == [201] for q in qs):
                return [word(i) for i in range(12)], None, live
            ans = []
            for j, line in enumerate(qs):
                code = line[-5]
                if code == 99:
                    code = int(state[j, x.VALUE].argmax())
                ans.append(word(code))
            return ans, None, None

        def toy_ids(text):
            _, origin, _, service = text[:-1].split()
            return [80, 99 if origin == "there" else ord(origin)-65,
                    81, ord(service)-97]

        original, previous = [], []
        for j, (_, r) in enumerate(block):
            m = s.ROUTES[2][r][0]
            rec = dict(first=word(j), there=word(j), echo=word(j), live=word(m), separate=word(m))
            original.append(dict(replies=rec, saved=freeze(live[j])))
            previous.append(dict(same=1, answers=[word(m if q=="live" else j ^ int(flag))
                                                 for q, _, flag in x.prior.TESTS]))
        with patch.object(x.o, "reply", fabricated), patch.object(x.o.t, "pack", return_value=[[201]]*114):
            def simulate(reverse):
                return x.trial(None, None, toy_ids, letters, block, original, previous,
                               (contacts, mean, {}), reverse, lambda: None)
            rows = simulate(False)
            self.assertEqual(rows, simulate(True))
            for row in rows:
                self.assertEqual(row["anchors"], 13)
                for n, (channel, d) in enumerate(x.TASKS):
                    if channel != "conflict":
                        self.assertEqual(row["outputs"][n], word(d))
            original[3]["replies"]["there"] = word(4)
            with self.assertRaises(AssertionError):
                simulate(True)

    def test_all_channels(self):
        import torch
        self.assertEqual(x.RUNS, s.RUNS)
        self.assertEqual(x.CHANNELS, s.LABELS)
        self.assertEqual(x.prior.TESTS, tuple(s.OLD))
        live = torch.full((12, 28197), .125)
        values = torch.arange(23 * 128).reshape(23, 128).float() / 4700
        mean = values.double().mean(0).float()
        question = [[1, 142, 2] for _ in range(12)]
        printouts = [[[1, 37 + j, 2] for _ in range(12)] for j in s.RANGE]
        given = printouts[9]
        for name, k in x.TASKS:
            q, activity = x.conditions(name, k, live, values, mean, question, printouts, given)
            if name == "cold":
                self.assertIsNone(activity)
                self.assertEqual(q, [[0, 1, 37 + k, 2]] * 12)
                continue
            self.assertNotEqual(activity.data_ptr(), live.data_ptr())
            candidate = live.clone()
            if name == "conflict":
                self.assertEqual(q, given)
                candidate[:, -258:-130] = values[k]
            elif name in ("trace", "half", "center"):
                self.assertEqual(q, question)
                v = values[k]
                if name == "center":
                    v = v - mean
                if name != "trace":
                    v = .5 * v
                candidate[:, -258:-130] = v
            else:
                self.assertEqual(q, printouts[k])
                if name == "clear":
                    candidate[:, -258:-130] = 0.
            self.assertTrue(torch.equal(candidate, activity))
        self.assertTrue(torch.all(live == .125))


if __name__ == "__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    unittest.main()
