"""Secondary POLYWRITE numerical audit. Check both sides by matrix games.

This check never calls the ratio solver that gave the critical fractions. It
uses separate direct numerical minimax proposals and integer enclosures at
the two rational rates, 4.75e-6 outside each original bound. It regenerates
the rival columns with the legacy one-bank margin code.
"""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import time
import shutil
import sys
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import heavyrows_exam as root
import polywrite_grade as grade
from heavyrows_exam import ex, fit, proof
from rowload import csv_file
import foothold_lp as lp

SHIFT = 475
S = proof.SCALE
Z = proof.UNIT


def direct(d, bounds, h, rate):
    """Integer directed rounding after a compulsory *known* rational rate."""
    if not (h.dtype == np.int64 and h.min() >= -12 and h.max() <= 12 and 0 < rate < Z):
        raise ValueError("unexpected dictionary or radius")
    # Absolute numerator bounded by 13 * 2^26 * 10^8 < 2^63.
    low, high = bounds
    l = ((Z-rate)*low-(rate*S)*h[:, None])//Z
    u = -(((rate*S)*h[:, None]-(Z-rate)*high)//Z)
    game = (1-rate/Z)*d-(rate/Z)*h[:, None]
    q, p = lp.solve(game)[:2]
    lo, hi = proof.enclose((l, u), q, p)
    dig = sha256()
    for mix in (q, p):
        dig.update(proof.weights(mix).astype("<i8").tobytes())
    return lo, hi, dig.digest()


@torch.no_grad()
def repeat(path, rows, mode, seed, back):
    net, _ = root.prepare(path, mode, seed)
    data = ex.deck("delay")
    frames = fit.glyphs(data)
    matrices = net.activity(frames[:, 0]).update.numpy()
    answers = ex.targets(data)[1].numpy()
    trials = []
    for j in (range(287, -1, -1) if back else range(288)):
        k = (mode, seed, data[j]["pair"], data[j]["side"], data[j]["role"])
        if k not in rows:
            continue
        reference = rows[k]
        y = answers[j]
        d = lp.margin_matrix(matrices[j], y)
        bounds = proof.directed(matrices[j], y)
        incoming = frames[j, 1, :, -192:].numpy()
        words = incoming[incoming[:, :27].sum(-1) > 0]
        # Independent recomputation of atoms by treating them as a small bank.
        indices = np.arange(lp.KEYS) % len(words)
        hs = -lp.margin_matrix(words[indices], y).T
        assert np.all(hs == hs.astype(np.int64))
        hs = np.unique(hs.astype(np.int64), axis=0)
        assert len(hs) == int(reference["atoms"])
        result = dict(zip(("mode", "seed", "pair", "side", "role"), k))
        hashes = {}
        for tag, rivals in (("fixed", [hs.max(0)]), ("adapt", hs)):
            for edge in ("l", "h"):
                rate = int(reference[tag+"_"+edge]) + (-SHIFT if edge == "l" else SHIFT)
                assert 0 < rate < Z
                if back:
                    rivals = rivals[::-1]
                vals = [direct(d, bounds, r, rate) for r in rivals]
                result[tag+"_"+edge] = min(t[int(edge == "h")] for t in vals)
                hashes[tag, edge] = sorted(t[2] for t in vals)
        dig = sha256()
        for tag in sorted(hashes):
            for val in hashes[tag]:
                dig.update(val)
        trials.append(dict(**result, proof=dig.hexdigest()))
    return trials[::-1] if back else trials


def main():
    start = time.monotonic()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    assert not (args.reverse and args.write)
    fit.setup()
    if sys.platform == "win32":
        import ctypes as ct
        kernel = ct.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = ct.c_void_p
        kernel.SetPriorityClass.argtypes = (ct.c_void_p, ct.c_ulong)
        assert kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x4000)
    path = fit.ordinary(args.work)
    data = grade.recovered()
    lookup = {(v["mode"], v["seed"], v["pair"], v["side"], v["role"]): v for v in data}
    assert len(lookup) == 1691
    counts = Counter()
    results = {}
    for mode, i in (grade.RUNS[::-1] if args.reverse else grade.RUNS):
        if shutil.disk_usage(path).free <= 17*2**30 or time.monotonic()-start > 1200:
            raise RuntimeError("audit resource limit")
        z = repeat(path, lookup, mode, i, args.reverse)
        results[mode, i] = z
        for r in z:
            for k in ("fixed", "adapt"):
                counts[k] += int(r[k+"_l"] > 0 > r[k+"_h"])
        print(mode, i, len(z), round(time.monotonic()-start, 2), flush=True)
    output = [r for k in grade.RUNS for r in results[k]]
    assert len(output) == len(data)
    csv_file(output, grade.HERE/"metrics/polywrite_brackets_001.csv", args.write)
    print(counts)
    assert counts["fixed"] == counts["adapt"] == len(data)


if __name__ == "__main__":
    main()
