"""Examiner-only sparse writes on the local ROWLOAD readers. No new fitting.

Provide the *same* scratch root and engine used for rowload_fit. Two separate
processes are required. This retains only compact proof and measurement records.
"""
import json
import os
from pathlib import Path
import shutil
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np
import torch
import rowload_exam as ex
import heavyrows as hr
import heavyrows_sparse as sp
from rowload_exam import fit, dt, proof, signature, store

N = 288


def endpoint(path):
    if getattr(path.lstat(), "st_file_attributes", 0) & (1024|4096|262144|4194304):
        raise ValueError("offline or redirected path")
    if path.is_symlink() or not path.is_file():
        raise ValueError("not a file")
    return json.loads(path.read_bytes())


def prepare(directory, mode, i):
    top = fit.ordinary(directory/("seed%d" % i))
    folder = fit.ordinary(top/mode)
    config = endpoint(top/"settings.json")
    assert config == fit.config(i, fit.glyphs(ex.deck("course")))
    assert endpoint(folder/"exam.json") == endpoint(folder/"reverse.json")
    z = next(t for t in hr.read("rowload_fits") if t["mode"] == mode and int(t["seed"]) == i)
    assert signature(config) == z["config"]
    assert signature(endpoint(folder/"exam.json")) == z["forward"]
    net, checks = dt.restore(top, mode, i, signature(config))
    assert z["weights"] == checks["weights"] == dt.digest_array(dt.vector(net))
    return net, checks["weights"]


def compact_proof(bank, label):
    lo, hi, q, p, _, _ = ex.cert(bank, label)
    return dict(lo=lo, hi=hi, proof=signature([
        proof.weights(t).tolist() for t in (q, p)]))


@torch.no_grad()
def measure(net, mode, seed, reverse):
    rows = ex.deck("delay")
    frames = fit.glyphs(rows)
    _, keys = ex.targets(rows)
    old, gap, q = [net.activity(s) for s in frames.unbind(1)]
    whole = ex.put(old.update, gap)
    before = old.update.numpy()
    after = whole.numpy()
    shares = q.query.double().numpy()
    carry = gap.carry.double().numpy()
    assert all(np.array_equal(z, z[::3].repeat(3, axis=0)) for z in (before, after, carry))
    assert 0 < carry.min() <= carry.max() <= 1
    assert 0 <= before.min() <= before[:, :, :189].max() <= 1
    residual = after[:, :, :189]-carry[:, :, None]*before[:, :, :189]
    excess = np.ptp(residual, axis=-1)-(1-carry)
    assert 12*float(excess.max()) + 1.e-10 < float(hr.rl.SLACK)
    history = {}
    for j in list(range(0, N, 3))[::(-1 if reverse else 1)]:
        group = rows[j:j+3]
        pair, side = group[0]["pair"], group[0]["side"]
        if pair not in sp.PAIRS:
            continue
        assert len({(w["pair"], w["side"]) for w in group}) == 1
        assert [w["role"] for w in group] == [0, 1, 2]
        assert len({tuple(v) for v in keys[j:j+3].tolist()}) == 3
        c = carry[j]
        score = (1.-c)*np.max(shares[j:j+3], axis=0)
        paths = {"random": sp.shuffled(pair, side),
                 "ranked": sorted(range(32), key=lambda h: (-score[h], h))}
        for name in (reversed(sp.KINDS) if reverse else sp.KINDS):
            order = paths[name]
            for count in (reversed(sp.CUT) if reverse else sp.CUT):
                chosen = np.zeros(32, dtype=bool)
                chosen[order[:count]] = True
                v = np.where(chosen[:, None], after[j], before[j])
                assert np.array_equal(v[~chosen], before[j][~chosen])
                assert np.array_equal(v[chosen], after[j][chosen])
                rec = dict(mode=mode, seed=seed, pair=pair, side=side, kind=name, budget=count,
                           mask="m"+"".join("y" if t else "n" for t in chosen))
                for pc in hr.rl.CUTS:
                    rec["actual"+str(pc)] = sum(proof.measured_rate(t, pc) for t in c[chosen])
                for r in ((2, 1, 0) if reverse else (0, 1, 2)):
                    item = compact_proof(v, keys[j+r].numpy())
                    for k, val in item.items():
                        rec[k+str(r)] = val
                history[pair, side, name, count] = rec
    assert len(history) == 256
    return [history[k] for k in sorted(history)]


def main():
    p = fit.parse(__doc__)
    p.add_argument("--reverse", action="store_true")
    args = p.parse_args()
    start = time.monotonic()
    root = fit.ordinary(args.work)
    fit.setup()
    if os.name == "nt":
        import ctypes as c
        w = c.WinDLL("kernel32", use_last_error=True)
        w.GetCurrentProcess.restype = c.c_void_p
        w.SetPriorityClass.argtypes = (c.c_void_p, c.c_ulong)
        assert w.SetPriorityClass(w.GetCurrentProcess(), 0x4000)
    dest = fit.ordinary(root/"heavyrows", create=True)
    steps = [(i, k) for i in args.seeds for k in args.modes]
    previous = sum(float(endpoint(p)["seconds"]) for p in dest.glob("check_*.json"))
    def room():
        if (time.monotonic()-start+previous > 40*60 or
                sum(p.lstat().st_size for p in dest.iterdir()) > 140*2**20 or
                shutil.disk_usage(dest).free <= 17*2**30):
            raise RuntimeError("resource limit")
    for i, mode in (steps[::-1] if args.reverse else steps):
        room()
        then = time.monotonic()
        net, weights = prepare(root, mode, i)
        data = measure(net, mode, i, args.reverse)
        payload = dict(weights=weights, cases=data, code=dt.digest(Path(__file__)))
        tag = "check_%d_%s" % (i, mode)
        if args.reverse:
            assert payload == endpoint(dest/(tag+".json"))["doc"]
        local = dest/(tag+("_back.json" if args.reverse else ".json"))
        dt_s = time.monotonic()-then
        if local.exists():
            assert payload == endpoint(local)["doc"]
        else:
            store(local, dict(doc=payload, seconds=dt_s))
        print(i, mode, signature(payload), round(dt_s, 2), flush=True)
        room()


if __name__ == "__main__":
    main()
