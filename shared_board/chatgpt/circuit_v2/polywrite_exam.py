"""Calculate POLYWRITE critical fractions on the six frozen public readers."""
from pathlib import Path
from math import ceil
import argparse
import os
import shutil
import sys
import time
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import polywrite as pw
import heavyrows as hr
import heavyrows_exam as root
from heavyrows_exam import ex, fit, dt, signature, store


def check_rate(before, after, carry, mixture, words):
    # Reconstruct an admissible mixture by renormalising each row on the
    # exact measured carry. A zero-weight row defaults to the first atom.
    # Check this mixture against the actual float32 bank. The sum has at most
    # 18 nonnegative terms. Include 1e-9 logit units of rounding allowance.
    mix = mixture.astype(np.float64).copy()
    mix[mix.sum(1) == 0, 0] = 1.
    ratios = mix/mix.sum(1)[:, None]
    ideal = carry[None, :].astype(np.float64)*before-(1.-carry[None, :].astype(np.float64))*(ratios @ words).T
    return ceil((float(np.abs(ideal-after).max())+1.e-9)*pw.UNIT)


@torch.no_grad()
def measure(net, mode, i, reverse):
    data = ex.deck("delay")
    frames = fit.glyphs(data)
    _, answers = ex.targets(data)
    old, gap, _ = [net.activity(v) for v in frames.unbind(1)]
    before = old.update
    after = ex.put(before, gap)
    for z in (before, after, gap.carry, gap.mix):
        assert torch.equal(z, z[::3].repeat_interleave(3, 0))
    gold = {(int(r["pair"]), int(r["side"]), int(r["role"])): r
            for r in hr.read("rowload_trials") if r["mode"] == mode and int(r["seed"]) == i}
    assert len(gold) == len(data) == 288
    out = {}
    for j in (range(287, -1, -1) if reverse else range(288)):
        case = data[j]
        info = {k: case[k] for k in ("pair", "side", "role")}
        r = gold[tuple(info.values())]
        y = answers[j].numpy()
        a, b, q, p, d, box = ex.cert(before[j].numpy(), y)
        assert (a, b) == (int(r["old_l"]), int(r["old_h"]))
        if a <= pw.TOL:
            continue
        lo, hi, _, _, later, _ = ex.cert(after[j].numpy(), y)
        assert (lo, hi) == (int(r["gap_l"]), int(r["gap_h"]))
        glyphs = frames[j, 1, :, -192:].numpy()
        use = glyphs[:, :27].sum(1) > 0
        shares = gap.mix[j].numpy()
        assert shares.shape == (18, 32) and not shares[~use].any() and shares.min() >= 0
        harm = pw.harms(glyphs[use], y)
        carry = gap.carry[j].numpy()
        result = pw.probe(d, box, carry, harm, a, b)
        residual = check_rate(d, later, carry, shares[use].T, harm)
        assert 0 <= residual < 1000000 and hi+residual >= result["after_l"]
        out[j] = dict(mode=mode, seed=i, **info, observed_l=lo, observed_h=hi,
                      residual=residual, **result)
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
    dest = fit.ordinary(base/"polywrite", create=True)
    previous = sum(float(root.endpoint(p)["seconds"]) for p in dest.glob("*.json"))
    def guard():
        if (time.monotonic()-start+previous > 3400 or
                sum(p.lstat().st_size for p in dest.iterdir()) > 245*2**20 or
                shutil.disk_usage(dest).free <= 17*2**30):
            raise RuntimeError("resource limit")
    scripts = {k: dt.digest(HERE/(k+".py")) for k in
               ("heavyrows_exam", "rowload_proof", "polywrite", "polywrite_exam")}
    for mode, i in (root.sp.RUNS[::-1] if args.reverse else root.sp.RUNS):
        guard()
        then = time.monotonic()
        net, weights = root.prepare(base, mode, i)
        payload = dict(weights=weights, proofs=measure(net, mode, i, args.reverse), scripts=scripts)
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
