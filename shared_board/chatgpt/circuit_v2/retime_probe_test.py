"""RETIME B dry tests. Synthetic arrays exercise the adapter without any model, Torch or private data."""
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import retime_live as live
from retime_live import probe, pin


class Array(np.ndarray):
    """Only the small tensor interface used by the contact adapter."""
    requires_grad = False

    def clone(self):
        return self.copy()

    def detach(self):
        return self

    def equal(self, other):
        return np.array_equal(self, other)

    def double(self):
        return self.astype("float64")

    def new_tensor(self, values):
        return np.asarray(values, dtype=self.dtype).view(Array)

    def softmax(self, axis):
        e = np.exp(self - self.max(axis=axis, keepdims=True))
        return e / e.sum(axis=axis, keepdims=True)


class Fixture:
    def __init__(self):
        self.at = self
        self.hook = None

    def register_forward_hook(self, callback):
        assert self.hook is None
        self.hook = callback
        return SimpleNamespace(remove=lambda: setattr(self, "hook", None))

    def __call__(self, obs):
        x, _, valid = obs
        r = x[:, :, probe.FEATURE]
        site = x[:, :, 0] - 3.*r
        if self.hook:
            self.hook(self, (), site[:, :, None])
        return r, r, site + 16.*r


class TrialTests(unittest.TestCase):
    def test_gate(self):
        command = Fixture()
        author = SimpleNamespace(command=command)
        x = np.zeros((1, 3, 136), dtype="float32").view(Array)
        x[0, :, 0] = (2., 1., -2.)
        x[0, :, probe.FEATURE] = (0., .25, .875)
        obs = (x, None, np.ones((1, 3), dtype=bool))
        original, raw = x.copy(), command(obs)
        results = {}
        for arm in probe.ARMS:
            with probe.route(author, arm):
                choice, _, site = author.command(obs)
                results[arm] = (choice, site)
            self.assertIs(author.command, command)
            self.assertIsNone(command.hook)
            self.assertTrue(x.equal(original))
        for name in ("normal", "sham"):
            a, b = results[name]
            self.assertTrue(a.equal(raw[0]) and b.equal(raw[2]))
        for name in ("cut", "site", "amount", "selective"):
            self.assertFalse(results[name][0].any())
        self.assertTrue(results["feature"][0].equal(raw[0]))
        self.assertTrue(results["site"][1].equal(x[:, :, 0] + 16.*x[:, :, probe.FEATURE]))
        self.assertTrue(results["feature"][1].equal(x[:, :, 0] - 3.*x[:, :, probe.FEATURE]))
        self.assertEqual(results["cut"][1].argmax(), 0)
        self.assertNotEqual(results["selective"][1].argmax(), results["site"][1].argmax())
        with self.assertRaises(RuntimeError):
            with probe.route(author, "cut"):
                raise RuntimeError("interrupt")
        self.assertIs(author.command, command)

    def test_no_model(self):
        live.dry()
        self.assertNotIn("torch", sys.modules)

    def test_reverse_and_spoils(self):
        # A simple state stub checks the actual branch scheduler and scoring code.
        class Surface:
            def lines(self, text):
                return (np.array(live.WORD.findall(text[0])).view(Array),)

            def ids(self, word):
                return [8]

        class Stub(live.Study):
            def __init__(self, reverse):
                self.reverse = reverse
                self.author = SimpleNamespace(surface=Surface())
                self.fp = pin
                self.runner = SimpleNamespace(frozen=lambda s: s, examiner=lambda a, s, t:
                                              dict(code=pin([8, 3]), gap=[1., 1.]))

            def run(self, text, state, speech, arm):
                ident = pin([state, text])
                z = dict(order=2, site=0, depth=1, quality=[2.], signals=[8]*6 + [3]*9,
                         ids=[8, 3], raw=[8, 3], routes=[7], reply=dict(ended=True, attempts=0, text="bag"))
                return z, (ident, 1, 2), None, (2, 0, 0, 1., 1., 1., 1.)

        for phase in ("contact", "speech"):
            forward, _ = Stub(False).fresh(phase)
            backward, _ = Stub(True).fresh(phase)
            self.assertEqual(forward, backward)
            self.assertEqual(forward["totals"]["normal"], forward["totals"]["sham"])
            self.assertFalse(forward["checks"]["development_screen"])
            if phase == "speech":
                self.assertEqual(forward["totals"]["normal"]["whole"], 0)
                self.assertEqual(forward["totals"]["normal"]["attempted"], 24)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required")
    unittest.main()
