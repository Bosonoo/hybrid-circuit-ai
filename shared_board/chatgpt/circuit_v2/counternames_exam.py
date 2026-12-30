"""Cross all 96 directed histories with each interruption, in two processes.

The symbol inputs never include the answer, role or other bookkeeping fields.
The only probabilities measured at a bank are those of one of the frozen fits.
"""
import argparse
from hashlib import sha256
from pathlib import Path
import os
import shutil
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import counternames_cases as cc
import heavyrows_exam as root
from heavyrows_exam import ex, fit, dt, signature, store
import coattain as co
import polywrite as pw

SOURCES = ("counternames_cases", "counternames_exam", "dovetail_cases", "dovetail_cell",
           "rowload_fit", "rowload_exam", "rowload_proof", "foothold_lp",
           "coattain", "polywrite", "heavyrows_exam")


def inputs():
    cases = cc.deck()
    views = {}
    for key, panel in cases.items():
        x = fit.glyphs(panel)
        assert torch.equal(x, fit.glyphs([{"texts":r["texts"]} for r in panel]))
        views[key] = x
    return cases, views


def key(j):
    return dict(pair=j//6, side=j//3%2, role=j%3)


def verify_atoms(x, y):
    letters = x[:, -192:].numpy()
    atoms = pw.harms(letters[letters[:, :27].sum(1) > 0], y)
    assert np.all(atoms % pw.G == 0)
    return (atoms//pw.G).tolist()


def exam_line(net, x, answers, ask, first):
    parts = [net.activity(frame) for frame in x.unbind(1)]
    assert torch.equal(parts[0].update, first)
    allowed, early = ex.approved(parts, ask)
    before = first if len(parts) == 2 else ex.put(first, parts[1])
    after = ex.put(before, parts[-1])
    # Confirm no drift between the staged computation and ordinary inference.
    bank = net.initial(len(x))
    for frame in x.unbind(1):
        _, logits, bank = net(frame, bank)
    assert torch.equal(bank, after) and torch.equal(logits, ex.dc.readout(after, parts[-1].query))
    spell = ex.read(after, parts[-1].query, answers)
    return before, after, spell, allowed, early, parts[-1]


@torch.no_grad()
def measure(net, back, guard):
    rows, views = inputs()
    plain = views["plain"]
    ask, target = ex.targets(rows["plain"])
    y = target.numpy()
    base = net.activity(plain[:, 0]).update
    assert torch.equal(base, base[::3].repeat_interleave(3, 0))
    assert len(y) == 288
    eligible = {}
    for j in (range(287, -1, -1) if back else range(288)):
        lo, hi = ex.cert(base[j].numpy(), y[j])[:2]
        eligible[j] = (lo, hi)
    outputs = {}
    for label in (list(rows)[::-1] if back else rows):
        panel = rows[label]
        x = views[label]
        assert torch.equal(x[:, 0], plain[:, 0])
        assert all(torch.equal(p, q) for p, q in zip(ex.targets(panel), (ask, target)))
        gap = label.startswith("gap")
        if gap:
            assert torch.equal(plain[:, 1], x[:, -1])
            assert torch.equal(x[:, 1], x[0:1, 1].expand_as(x[:, 1]))
        before, after, spell, action, early, last = exam_line(net, x, y, ask, base)
        if gap:
            direct = net.activity(plain[:, -1])
            assert all(torch.equal(p, q) for p, q in zip(last, direct))
        assert torch.equal(before, before[::3].repeat_interleave(3, 0))
        proofs = {}
        for j in (range(287, -1, -1) if back else range(288)):
            if not j % 16:
                guard()
            lower, upper = eligible[j]
            fl, fh = ex.cert(after[j].numpy(), y[j])[:2]
            assert not (fh < -ex.TOL and spell[j])
            fields = dict(panel=label, **key(j), initial_l=lower, initial_h=upper,
                          final_l=fl, final_h=fh, correct=int(spell[j]), confident=int(action[j]),
                          early=int(early[j]))
            if gap:
                gl, gh, _, _, m, box = ex.cert(before[j].numpy(), y[j])
                fields.update(post_l=gl, post_h=gh)
                if lower > ex.TOL and gh < -ex.TOL:
                    pl, ph = ex.per_position(m, box)
                    assert ph >= gl
                    fields.update(site_l=pl, site_h=ph)
                if lower > ex.TOL:
                    b, d = co.gaps(base[j].numpy(), y[j].tolist())
                    from rowload_proof import directed, SCALE
                    low, high = directed(base[j].numpy(), y[j])
                    assert all(int(l)*d <= t*SCALE*pw.G <= int(h)*d
                               for row, a, z in zip(b, low, high) for t, l, h in zip(row, a, z))
                    atoms = verify_atoms(x[j, 1], y[j])
                    r = co.proof(b, d, atoms)
                    base_r, fixed, adapt = r["values"]
                    assert 0 < base_r <= fixed <= adapt < 1
                    fields.update(universal=str(base_r), fixed=str(fixed), adapt=str(adapt),
                                  receipt=r["witness"])
            proofs[j] = fields
        outputs[label] = dict(panel=label, input=dt.digest_array(x), after=dt.digest_array(after),
                              before=dt.digest_array(before), rows=[proofs[i] for i in sorted(proofs)])
    return signature(rows), [outputs[lab] for lab in rows]


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work", type=Path)
    cli.add_argument("--reverse", action="store_true")
    args = cli.parse_args()
    start = time.monotonic()
    base = fit.ordinary(args.work)
    fit.setup()
    if os.name == "nt":
        import ctypes as c
        w = c.WinDLL("kernel32", use_last_error=True)
        w.GetCurrentProcess.restype = c.c_void_p
        w.SetPriorityClass.argtypes = (c.c_void_p, c.c_ulong)
        assert w.SetPriorityClass(w.GetCurrentProcess(), 0x4000)
    dest = fit.ordinary(base/"counternames", create=True)
    previous = sum(float(root.endpoint(p)["seconds"]) for p in dest.glob("*.json"))
    def guard():
        if (time.monotonic()-start+previous > 7200 or
                sum(p.lstat().st_size for p in dest.iterdir()) > 224*2**20 or
                shutil.disk_usage(dest).free <= 17*2**30):
            raise RuntimeError("resource limit")
    scripts = {k: dt.digest(HERE/(k+".py")) for k in SOURCES}
    for mode, i in (root.sp.RUNS[::-1] if args.reverse else root.sp.RUNS):
        guard()
        local = dest/(f"{mode}_{i}"+("_back.json" if args.reverse else ".json"))
        if local.exists():
            doc = root.endpoint(local)["doc"]
            assert scripts == doc["scripts"]
            if args.reverse:
                assert doc == root.endpoint(dest/f"{mode}_{i}.json")["doc"]
            continue
        then = time.monotonic()
        net, weights = root.prepare(base, mode, i)
        digest, panels = measure(net, args.reverse, guard)
        payload = dict(weights=weights, deck=digest, panels=panels, scripts=scripts)
        tag = f"{mode}_{i}"
        if args.reverse:
            assert payload == root.endpoint(dest/(tag+".json"))["doc"]
        local = dest/(tag+("_back.json" if args.reverse else ".json"))
        seconds = time.monotonic()-then
        if local.exists():
            assert root.endpoint(local)["doc"] == payload
        else:
            store(local, dict(doc=payload, seconds=seconds))
        print(mode, i, len(payload["panels"]), signature(payload), round(seconds, 2), flush=True)
        guard()


if __name__ == "__main__":
    main()
