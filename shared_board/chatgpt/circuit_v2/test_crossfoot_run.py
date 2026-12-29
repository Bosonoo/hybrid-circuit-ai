"""Driver isolation and optional CPU gradient parity with tiny artificial logits."""
import math
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest

import crossfoot_run as run
import crossfoot_loss as loss
from test_crossfoot_loss import batch


class DriverTest(unittest.TestCase):
    def test_rejects_link_or_git_and_preserves_source(self):
        with TemporaryDirectory() as home:
            d = Path(home)
            with patch.object(run.shutil, "disk_usage", return_value=SimpleNamespace(free=17*2**30)):
                with self.assertRaises(RuntimeError):
                    run.require_space(d)
                self.assertFalse((d / run.STUDY).exists())
            (d / ".git").mkdir()
            with self.assertRaises(ValueError):
                run.require_space(d)
            with self.assertRaises(ValueError):
                run.where(d, 1, "fork", "fit")

    def test_paths_and_identity(self):
        for arm in loss.ARMS:
            with TemporaryDirectory() as home:
                root = Path(home)
                baseline = dict(arm="fork")
                trainer = SimpleNamespace(blueprint=lambda: baseline,
                    active=lambda: ("model", dict(base=1)), workspace="old",
                    folder=lambda h, i: h / "prior", verify=lambda p: dict(cfg=baseline),
                    pin=lambda cfg: "reference", sha=lambda path: "code")
                engine = SimpleNamespace(room="previous")
                parent = root / "prior" / "fork" / "fit"
                parent.mkdir(parents=True)
                (parent / "check.json").write_bytes(b"fixed")
                with run.variant(trainer, engine, root, 1, arm, False):
                    self.assertEqual(trainer.blueprint()["crossfoot"]["arm"], arm)
                    self.assertEqual(trainer.active()[1]["crossfoot"]["arm"], arm)
                    self.assertEqual(arm, trainer.workspace(root, 1, "fork").parent.name)
                    self.assertEqual(engine.room(root, 1, "fork").name, "answers")
                    self.assertNotEqual(trainer.workspace(root, 1, "fork"), parent)
                    with self.assertRaises(AssertionError):
                        trainer.workspace(root, 2, "fork")
                self.assertEqual((parent / "check.json").read_bytes(), b"fixed")
                self.assertEqual(trainer.blueprint(), baseline)
                self.assertEqual((trainer.workspace, engine.room), ("old", "previous"))

    def test_scoped_loss_restored_on_failure(self):
        ordinary = lambda *args: None
        def error(*args):
            raise ValueError("interruption")
        teach = SimpleNamespace(term=ordinary, MIX=(.25, .10, .25, .25, .15))
        with self.assertRaisesRegex(ValueError, "interruption"):
            run.training_step(teach, error, 1, "local")(None, [SimpleNamespace(arm="fork")], None, None, 1)
        self.assertIs(teach.term, ordinary)


def check_tensors():
    """Compare the actual mean-reduction wrapper to direct tensor addition."""
    import torch
    torch.set_num_threads(1)
    events, x, y = batch()
    ids, target = torch.tensor(x), torch.tensor(y)
    initial = torch.randn((len(x), 32), generator=torch.Generator().manual_seed(7))
    weights = (.25, .10, .25, .25, .15)

    def base(net, record, analyze):
        vals = torch.nn.functional.cross_entropy(record[0][2], target, reduction="none")
        return vals, (None, torch.arange(32) >= 0), 0., 0

    for arm in loss.ARMS:
        teacher = SimpleNamespace(term=base, MIX=weights)
        z = initial.clone().requires_grad_()
        record = ((None, None, z), None, None, (ids, None, None, target, None))
        counts = (ids % 8 == 4) | (ids % 8 == 5)
        ordinary = base(None, record, False)[0]
        formula = weights[3]*ordinary[counts].mean() + loss.contrast(z, ids, target, events, arm)
        expected, = torch.autograd.grad(formula, z)
        def step(*args):
            for _ in range(2):
                assert torch.equal(teacher.term(None, record)[0], ordinary)
            whole = teacher.term(None, record)[0]
            assert torch.equal(whole[~counts], ordinary[~counts])
            charge = whole[counts].mean() * weights[3]
            charge.backward()
            return dict(cost=charge.detach().item(), terms=[0., 0., 0., float(whole[counts].mean().detach()), 0.])

        with patch.object(loss, "lesson", return_value=events):
            saved = run.training_step(teacher, step, 1, arm)(None, [SimpleNamespace(arm="fork")], None, None, 1)
        assert torch.equal(z.detach(), initial) and teacher.term is base
        assert math.isclose(saved["cost"], formula.detach().item(), rel_tol=1.e-6)
        magnitude = (expected-z.grad).abs().max().item()
        assert magnitude < 1.e-6
        print(arm, "max gradient difference", magnitude, "extra", saved["crossfoot"]["bonus"])


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["--tensors"]:
        check_tensors()
    else:
        unittest.main()
