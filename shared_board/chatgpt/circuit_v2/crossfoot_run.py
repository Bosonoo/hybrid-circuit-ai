"""Isolated CROSSFOOT launcher. Reuse the pinned Fork pipeline, never its output paths.

Training augments one loss after the forward pass. Only the source stamps and
the storage locations are different in the free exam. Never patch a file.
"""
from contextlib import contextmanager, ExitStack
import argparse
import math
from pathlib import Path
import shutil
import stat
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import crossfoot_loss as obj

PHASES = ("check", "pre", "fit", "restore", "exam", "repeat")
BASE = "fork"
STUDY = "v2crossfoot30"


def require_space(home):
    if not __debug__:
        raise RuntimeError("Run with invariants enabled")
    for p in reversed((home, *home.parents)):
        s = p.lstat()
        if (not stat.S_ISDIR(s.st_mode) or stat.S_ISLNK(s.st_mode) or
                getattr(s, "st_file_attributes", 0) & 0x441400 or (p / ".git").exists()):
            raise ValueError("Use a local private data folder outside Git")
    if shutil.disk_usage(home).free < 17 * 2**30 + 160 * 2**20:
        raise RuntimeError("Insufficient space for the registered reserve and arm")


def where(home, seed, arm, name):
    if arm not in obj.ARMS or seed not in (1, 2, 3) or name not in ("fit", "answers"):
        raise ValueError("Unknown condition or destination")
    folder = home
    for part in (STUDY, str(seed), arm, name):
        folder = folder / part
        try:
            s = folder.lstat()
        except FileNotFoundError:
            folder.mkdir()
            s = folder.lstat()
        if not stat.S_ISDIR(s.st_mode) or stat.S_ISLNK(s.st_mode) or getattr(s, "st_file_attributes", 0) & 0x441400:
            raise ValueError("No linked or offline working folder")
    return folder


def augment(record, ordinary, events, arm, share, gradients=False):
    """Apply the bonus once via the original mean over count tokens.

    Only applied to the third loss call (all eight independent questions).
    Do not modify any tensor in the forward record, including scores or labels.
    """
    import torch
    scores = record[0][2]
    branches, _, _, labels, _ = record[3]
    assert scores.requires_grad and share > 0
    assert branches.shape == labels.shape == ordinary.shape and len(scores) == len(labels)
    assert int(branches.min()) == 0 and int(branches.max()) == 31
    selected = (branches.remainder(8) == 4) | (branches.remainder(8) == 5)
    bonus = obj.contrast(scores, branches, labels, events, arm)
    # Original step computes share * mean(augmented[selected]). The sum of
    # the contributions is exactly bonus up to floating-point reduction error.
    augmented = ordinary + torch.where(selected, bonus / share, 0.)
    old = ordinary[selected].mean()
    increase = (augmented[selected].mean() - old) * share
    assert torch.isclose(increase.detach(), bonus.detach(), atol=2.e-6, rtol=3.e-6)
    info = dict(ordinary=float(old.detach()), bonus=float(bonus.detach()))
    if gradients:
        for key, term in (("ordinary_grad", old * share), ("bonus_grad", bonus)):
            g, = torch.autograd.grad(term, scores, retain_graph=True)
            assert torch.isfinite(g).all() and not g[~selected].count_nonzero()
            info[key] = float(g.norm())
        if not info["bonus_grad"] > 0:
            raise ValueError("no initial gradient")
    return augmented, info


def training_step(teach, step, seed, arm):
    """Scoped substitution in a single, isolated training process.

    Fork makes exactly three loss calls per update. Verify the earlier two
    and apply the new objective only to the independent-question record.
    """
    original = teach.term

    def perform(net, part, opt, row, j):
        calls = []
        assert part[-1].arm == BASE
        events = obj.lesson(seed, j)
        assert teach.MIX == (.25, .10, .25, .25, .15)

        def charge(network, record, analyze=False):
            loss, evidence, gap, cuts = original(network, record, analyze)
            if len(calls) < 2:
                calls.append(None)
            elif len(calls) == 2:
                # A changed call order or a different pooling contract must fail.
                assert int(evidence[1].sum()) == 32
                loss, note = augment(record, loss, events, arm, teach.MIX[3], gradients=j == 1)
                calls.append(note)
            else:
                raise RuntimeError("unexpected extra loss call")
            return loss, evidence, gap, cuts

        with patch.object(teach, "term", charge):
            item = step(net, part, opt, row, j)
        assert len(calls) == 3 and calls[:2] == [None, None]
        note = calls[-1]
        item["crossfoot"] = note
        expected = sum(w * x for i, (w, x) in enumerate(zip(teach.MIX, item["terms"], strict=True))
                       if i != 3) + note["ordinary"] * teach.MIX[3] + note["bonus"]
        assert math.isclose(item["cost"], expected, abs_tol=1.e-5, rel_tol=5.e-6)
        return item

    return perform


@contextmanager
def variant(fit, run, root, seed, arm, training):
    """Scope changes to the single-process CLI. Preserve all BARTER files and hashes."""
    assert arm in obj.ARMS and seed in (1, 2, 3)
    original = fit.blueprint
    active = fit.active
    old = fit.folder(root, seed) / BASE / "fit"
    baseline = fit.verify(obj.regular(old / "check.json"))["cfg"]
    stamp = dict(arm=arm, reference=BASE, weight=obj.WEIGHT,
                 driver=fit.sha(Path(__file__)), loss=fit.sha(Path(obj.__file__)),
                 contract=fit.sha(Path(obj.divergence.__code__.co_filename)),
                 control=fit.pin(baseline))

    def destination(h, i, a, name):
        assert (h, i, a) == (root, seed, BASE)
        return where(h, i, arm, name)

    def configuration(*args):
        cfg = original(*args)
        assert cfg == baseline
        return dict(cfg, crossfoot=stamp)

    def restored(*args):
        actor, cfg = active(*args)
        return actor, dict(cfg, crossfoot=stamp)

    with ExitStack() as stack:
        stack.enter_context(patch.object(fit, "workspace", lambda h, i, a: destination(h, i, a, "fit")))
        stack.enter_context(patch.object(run, "room", lambda h, i, a: destination(h, i, a, "answers")))
        stack.enter_context(patch.object(fit, "blueprint", configuration))
        stack.enter_context(patch.object(fit, "active", restored))
        if training:
            step = training_step(fit.teach, fit.teach.step, seed, arm)
            stack.enter_context(patch.object(fit.teach, "step", step))
        yield


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("home", type=Path)
    parser.add_argument("seed", type=int, choices=(1, 2, 3))
    parser.add_argument("arm", choices=obj.ARMS)
    parser.add_argument("phase", choices=PHASES)
    args = parser.parse_args()
    h, i, a, stage = args.home.absolute(), args.seed, args.arm, args.phase
    require_space(h)
    import barter_run as run
    fit = run.fit
    run.setup()
    print("CROSSFOOT", a, i, stage, "using the Fork training and exam routines", flush=True)
    train = stage in ("pre", "fit")
    with variant(fit, run, h, i, a, train):
        if stage == "check":
            fit.check(h, i, BASE)
        elif train:
            fit.train(h, i, stage, BASE)
        elif stage == "restore":
            print("Restored", fit.active(h, i, BASE)[1]["model"])
        else:
            run.run(h, i, BASE, stage)


if __name__ == "__main__":
    main()
