"""Score BLOCKSWAP on the public outputs only. No private data required."""
from fractions import Fraction as F
from pathlib import Path
from statistics import median
import argparse
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import factortable_cases as fc
import factortable_grade as fg
import factortable_layout as gl
import blockswap_core as bc


def read_arms():
    meta = iter(gl.load("blockruns"))
    main = iter(v for v in gl.load("runs") if v["split"] == "physical" and v["step"] == "32000")
    raw = iter(gl.load("blocksymbols"))
    _, receipts = fg.trajectories()
    for uid, edges, _, _, ref, labels, a, b in fg.witnesses(receipts):
        if uid[3:] != (32000, "physical"):
            continue
        job = uid[:3]
        item = next(main)
        assert fg.key(item) == job
        l, r, u, v = edges
        mirror = fg.boards(job[0])[1]
        preds = {"physical": (a, b)}
        for kind in bc.BLOCKS:
            line = next(meta)
            assert fg.key(line) == job and line["split"] == kind
            assert line["template"] == bc.SHAPES[kind]
            assert all(line[s] == item[s] for s in ("model", "hidden"))
            arrays = {}
            for d, n in (("forward", len(l)), ("inverse", int((v < gl.TRAIN).sum()))):
                parts = []
                for j in range((n+gl.CHUNK-1)//gl.CHUNK):
                    row = next(raw)
                    assert fg.key(row) == job and row["split"] == kind
                    assert row["direction"] == d and int(row["index"]) == j
                    parts.append(row["choices"])
                arrays[d] = np.array(gl.unpacked(parts, n))
            x = arrays["forward"]
            y = np.empty_like(x)
            y[mirror < 0] = arrays["inverse"]
            y[mirror >= 0] = x[mirror[mirror >= 0]]
            assert fc.signature([x.tolist(), y.tolist()]) == line["digest"]
            preds[kind] = x, y
        yield job, edges, ref, labels, preds
    assert next(meta, None) is next(main, None) is next(raw, None) is None


def one_side(l, r, target, ref, labels, predictions):
    right, clean, better, worse = bc.switches(predictions, target, l, r, labels, ref)
    total, freq, macro, ppm = fg.total, fg.freq, fg.macro, fg.ppm
    tab = {}
    gains = {}
    for group, keep in (("any", np.ones(len(l), dtype=bool)), ("clean", clean)):
        ns = freq(target, keep)
        if not ns.any():
            raise ValueError("empty set")
        def rate(hit):
            return macro(freq(target, hit & keep), ns)
        sc = {k: rate(hit) for k, hit in zip(predictions, right)}
        best = max(sc[k] for k in bc.BLOCKS)
        advantage = sc["physical"]-best
        count = total(ns)
        gains[group] = count, advantage
        rows = dict(edges=int(keep.sum()), targets=count, gain=ppm(advantage), best=ppm(best),
                    both_only=int((better & keep).sum()), any_single_only=int((worse & keep).sum()),
                    both_only_ppm=ppm(rate(better)), any_single_only_ppm=ppm(rate(worse)))
        for i, name in enumerate(predictions):
            rows[name+"_hit"] = int((right[i] & keep).sum())
            rows[name+"_ppm"] = ppm(sc[name])
            rows[name+"_ties"] = int(((predictions[name] == fc.COUNT) & keep).sum())
            rows[name+"_spoiled"] = int((keep & ~right[0] & right[i]).sum())
            rows[name+"_repaired"] = int((keep & right[0] & ~right[i]).sum())
        tab[group] = rows
    return tab, gains


def energies():
    source = iter(gl.load("blockenergy"))
    answer = {}
    for job in fc.order():
        total = 0.
        for key in bc.BLOCKS:
            row = next(source)
            assert fg.key(row) == job and row["block"] == key
            e, a, b, c, off, d = (float(row[k]) for k in (
                "centred", "start", "command", "residual", "off", "difference"))
            assert e > 0 and min(a, b, c, off) >= 0
            assert abs(e-a-b-c) < 1.e-11*e
            assert abs(off-(b+c if key[0] == "v" else a+c)/e) < 1.e-11
            assert abs(d/e-2*off*fc.COUNT/(fc.COUNT-1)) < 1.e-10
            if key == "d1":
                assert d == 0
            else:
                total += off
        answer[job] = total/3.
    assert next(source, None) is None
    return answer


def grade():
    off = energies()
    comparing, cuts = {}, []
    check = {(fg.key(v), v["panel"]): v for v in gl.load("panels")
             if v["step"] == "32000" and v["split"] == "physical" and v["destination"] == "practised"}
    for job, (l, r, u, v), ref, labels, preds in read_arms():
        for panel, (lo, hi) in fg.PANELS.items():
            left = (lo <= u) & (u < hi)
            right = left & (v < gl.TRAIN)
            for direction, t, ok in ((0, u, left), (1, v, right)):
                cond = {k: p[direction][ok] for k, p in preds.items()}
                data, gains = one_side(l[ok], r[ok], t[ok], ref, labels, cond)
                for mode in data:
                    info = dict(panel=panel, side=("u", "v")[direction], subset=mode)
                    cuts.append(bc.public_record(job, dict(**info, **data[mode])))
                if direction:
                    original = check[job, panel]
                    assert int(original["clean_ppm"]) == data["clean"]["physical_ppm"]
                    assert int(original["retained"]) == gains["clean"][0]
                    assert int(original["taught_ppm"]) == data["any"]["physical_ppm"]
                    comparing[job, panel] = gains["clean"]
    paired, gates = [], []
    for arm in ("rule", "permute"):
        for table in fc.TABLES:
            for panel in fg.PANELS:
                effects, contrast, gain0, retained = [], [], [], []
                for seed in fc.STARTS:
                    a, b = (table, seed, arm), (table, seed, arm+"0")
                    n, diff = comparing[a, panel]
                    m, old = comparing[b, panel]
                    gap = off[b]-off[a]
                    effects.append(diff)
                    gain0.append(old)
                    contrast.append(gap)
                    retained.append(n >= 270)
                    paired.append(bc.public_record(a, dict(panel=panel,
                        eligible=n, eligible0=m, gain=fg.ppm(diff), gain0=fg.ppm(old),
                        off=off[a], off0=off[b], relief=gap)))
                reach = median(effects)
                relief = median(contrast)
                gates.append(dict(arm=arm, table=table, panel=panel, coverage=sum(retained),
                    gain=fg.ppm(reach), gain0=fg.ppm(median(gain0)), relief=relief,
                    block_ok=int(reach >= F(1, 10) and all(retained)), energy_ok=int(relief >= .10)))
    assert len(cuts) == len(fc.order())*12
    return {"blockdetail": cuts, "blockpaired": paired, "blockgates": gates}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use assertions")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    result = grade()
    for key, rows in result.items():
        gl.save(key, rows, args.write)
    for gate in result["blockgates"]:
        if gate["panel"] == "all":
            print(gate)
