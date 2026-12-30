"""Optimize the rate advantage over dictionaries, before any fitted question update."""
from pathlib import Path
import argparse
import os
import shutil
import sys
import time
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import coattain as co
import spellrange as sr
import polywrite as pw
import heavyrows as hr
import heavyrows_exam as root
from heavyrows_exam import ex, fit, dt, signature, store


@torch.no_grad()
def measure(net, mode, seed, back, guard):
    data = ex.deck("delay")
    glyphs = fit.glyphs(data)
    _, targets = ex.targets(data)
    before = net.activity(glyphs[:, 0]).update
    assert str(before.dtype) == "torch.float32"
    old = {(int(r["pair"]), int(r["side"]), int(r["role"])): r
           for r in hr.read("coattain_trials") if r["mode"] == mode and int(r["seed"]) == seed}
    out = {}
    for j in (range(len(data)-1, -1, -1) if back else range(len(data))):
        if not j % 8:
            guard()
        line = data[j]
        key = tuple(line[v] for v in ("pair", "side", "role"))
        if key not in old:
            continue
        original = old[key]
        first = before[j].numpy()
        y = targets[j].numpy()
        bank, d = co.gaps(first, y.tolist())
        # Direct integer margins must also lie inside the old directed box.
        from rowload_proof import directed, SCALE
        lo, hi = directed(first, y)
        assert lo.shape == hi.shape == (len(bank), 32)
        assert all(int(l)*d <= t*SCALE*pw.G <= int(h)*d
                   for row, a, b in zip(bank, lo, hi) for t, l, h in zip(row, a, b))
        chars = glyphs[j, 1, :, -192:].numpy()
        atoms = pw.harms(chars[chars[:, :27].sum(1) > 0], y)
        assert np.all(atoms % pw.G == 0)
        info = sr.record(bank, d, y.tolist(), (atoms//pw.G).tolist(), original)
        checks = [sr.mass_test(v) for v in first]
        info.update(overs=sum(v[0] for v in checks), excess=max(v[1] for v in checks))
        out[j] = dict(mode=mode, seed=seed, pair=key[0], side=key[1], role=key[2], **info)
    assert len(out) == len(old)
    return [out[j] for j in sorted(out)]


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
    dest = fit.ordinary(base/"spellrange", create=True)
    previous = sum(float(root.endpoint(p)["seconds"]) for p in dest.glob("*.json"))
    def guard():
        if (time.monotonic()-start+previous > 21600 or
                sum(p.lstat().st_size for p in dest.iterdir()) > 248*2**20 or
                shutil.disk_usage(dest).free <= 17*2**30):
            raise RuntimeError("resource limit")
    scripts = {k: dt.digest(HERE/(k+".py")) for k in
               ("heavyrows_exam", "rowload_proof", "polywrite", "coattain", "spellrange", "spellrange_exam")}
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
        payload = dict(weights=weights, proofs=measure(net, mode, i, args.reverse, guard), scripts=scripts)
        tag = f"{mode}_{i}"
        if args.reverse:
            assert payload == root.endpoint(dest/(tag+".json"))["doc"]
        local = dest/(tag+("_back.json" if args.reverse else ".json"))
        seconds = time.monotonic()-then
        if local.exists():
            assert root.endpoint(local)["doc"] == payload
        else:
            store(local, dict(doc=payload, seconds=seconds))
        print(mode, i, len(payload["proofs"]), signature(payload), round(seconds, 2), flush=True)
        guard()


if __name__ == "__main__":
    main()
