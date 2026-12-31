"""FOURCORNERS. Exhaustive independent check via all perfect matchings.

Compute cell totals, rectangle incidence patterns and exact histograms.
This implementation reconstructs every decision directly from the export.
"""
from itertools import product
from pathlib import Path
import argparse
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fourcorners_cases as c
from fourcorners_scores import PREFIX, ticks
import factortable_layout as io
import rulepatch_cover as hist
import transversal_cover as cv

ind = c.private("rulepatchr_enumerate")
ind.c = c
ind.PREFIX = PREFIX
data, bounds_index = ind.data, ind.bounds_index
MODES = ("paired", "strict", "eligible")


def distribution(n, edges, sites, tests, reverse=False, cap=2**18, tick=lambda: None):
    """Histogram of the set of successful rectangles, with block 0 the low bit.

    Index directions are (trial, ordered row source, ordered column source).
    No extremizer, witness or feasibility map is used as input.
    """
    k = len(tests)
    h = len(sites)
    assert 1 <= h <= 6
    assert tests.shape == (k, len(edges), len(edges)) and tests.dtype == np.bool_
    counts = np.zeros((k, 2**h), dtype=np.int64)
    rows = [[e for e, z in enumerate(edges) if z[0] == i] for i in range(n)]
    cols = [[e for e, z in enumerate(edges) if z[1] == i] for i in range(n)]
    total = 0
    for m, bits in cv.blocks(n, edges, reverse=reverse, cap=cap):
        total += m
        ones = (1 << m) - 1
        # Keep one bit for each matching. First intersect the four corners,
        # then split the surviving sets by the other rectangles' decisions.
        patterns = [{0: ones} for _ in range(k)]
        for pos, points in enumerate(sites):
            tick()
            assert len(points) == len(set(points)) == 4
            four = [ones] * k
            for r, col in points:
                assert (r, col) not in edges
                pairs = [(e,f,bits[e] & bits[f]) for e in rows[r] for f in cols[col]]
                i,j,cover = zip(*(entry for entry in pairs if entry[-1]), strict=True)
                assert sum(b.bit_count() for b in cover) == m
                for ix, outcomes in enumerate(tests[:,i,j].tolist()):
                    if not four[ix]:
                        continue
                    merged = [0]
                    hist.mask_reduce(merged, outcomes, cover, ones)
                    four[ix] &= merged[0]
            for ix, mask in enumerate(four):
                if not mask:
                    continue
                src = patterns[ix]
                nxt = {}
                for v, bitmap in src.items():
                    yes = bitmap & mask
                    if yes:
                        nxt[v + (1 << pos)] = yes
                    if yes != bitmap:
                        nxt[v] = bitmap ^ yes
                patterns[ix] = nxt
        for j, shifts in enumerate(patterns):
            for v, bitmap in shifts.items():
                counts[j,v] += bitmap.bit_count()
    assert total and np.all(counts.sum(1) == total)
    return counts


def packet(z):
    bits = [v for v,a in enumerate(z) if a]
    vals = list(map(int.bit_count,bits))
    return len(bits), min(vals), max(vals), int(np.bitwise_and.reduce(bits)), int(np.bitwise_or.reduce(bits))


def reconcile(keys, tests, blocks, edges, total, fixed, details, rows, reverse, tick):
    matrix = distribution(23, edges, blocks, tests, reverse, 2**17 if reverse else 2**18, tick)
    for counts, (key, mode) in zip(matrix, product(keys, MODES), strict=True):
        tick()
        assert int(counts.sum()) == total
        expected = fixed[(*key,mode)]
        width, minimum, maximum, must, may = packet(counts)
        cell_targets = c.assignment(key[0])[3]
        if mode != "eligible":
            field = "always" if mode == "paired" else "always_clean"
            n = sum(1 << j for j, group in enumerate(cell_targets)
                    if all(details[(*key,i)][field]=="1" for i in group))
        else:
            n = sum(1 << j for j, group in enumerate(cell_targets)
                    if all(details[(*key,i)]["copied"]=="0" for i in group))
        assert n == must
        flags = "f"+"".join(str((must >> k)&1) for k in range(6))
        assert expected["fixed"] == flags
        assert int(expected["F4"]) == must.bit_count()
        assert int(expected["W4"]) == minimum and int(expected["B4"]) == maximum
        assert width <= 2**(may.bit_count()-must.bit_count())
        for p, amount in enumerate(counts):
            if amount:
                rows.append(dict(table=key[0],seed=key[1],decay=key[2],split=key[3],
                                 mode=mode, pattern=p, complete=p.bit_count(), matches=int(amount)))


def decisions(trials, fixed):
    known = list(data("gates"))
    assert len(known)==36
    assert len({(row["table"],row["seed"],row["mode"],row["controls"]) for row in known})==36
    for row in known:
        t,seed = int(row["table"]),int(row["seed"])
        total = int(row["controls"])
        mode = row["mode"]
        assert total in (35,43) and mode in MODES[:2]
        main = t,seed,1,"physical"
        # Use the original list of masks independently of the names of new ones.
        ref = c.parent.principal_masks()
        others = [k for k in trials if k[:2]==(t,seed) and k!=main and
                  (total==43 or k[-1].removesuffix("_reverse") in ref)]
        assert len(others)==total
        ok = all(int(trials[k]["common"])==276 and int(trials[k]["X0"])==24
                 for k in trials if k[:2]==(t,seed))
        assert int(row["practice"])==int(ok)
        suffix = "s" if mode=="strict" else ""
        for q in "FWB":
            assert row[q+"1"]==trials[main][q+suffix]
            assert row[q+"4"]==fixed[(*main,mode)][q+"4"]
        assert row["fixed"]==fixed[(*main,mode)]["fixed"]
        assert int(row["C1"])==max(int(trials[k]["B"+suffix]) for k in others)
        assert int(row["C4"])==max(int(fixed[(*k,mode)]["B4"]) for k in others)
        for suffix in ("1", "4"):
            assert int(row["D"+suffix])==int(row["F"+suffix])-int(row["C"+suffix])
        assert int(row["met"])==int(ok and int(row["W4"]) >= 1 and int(row["D1"]) > 0)


def main():
    par = argparse.ArgumentParser(description=__doc__)
    par.add_argument("--elapsed",type=float,default=0.)
    par.add_argument("--write",action="store_true")
    par.add_argument("--reverse",action="store_true")
    args=par.parse_args()
    tick=ticks(args.elapsed,args.write)
    assert not (args.reverse and args.write)
    weights,ordinary=ind.predictions()
    trials={bounds_index(r):r for r in data("bounds")}
    details={(*bounds_index(r),int(r["cell"])):r for r in data("cases")}
    fixed={(*bounds_index(r),r["mode"]):r for r in data("quads")}
    assert len(trials)==396 and len(details)==396*24 and len(fixed)==1188
    records, rows = [], []
    for table in sorted(c.TABLES,reverse=args.reverse):
        tick()
        edges,groups,fields=ind.grouping(table,weights,ordinary)
        keys=sorted(fields,reverse=args.reverse)
        assert len(keys)==132
        tests=np.stack([s for k in keys for hit,copy,_ in [fields[k]]
                        for s in [hit,hit & ~copy]])
        # Joint X by Y frequencies. There is no threshold on reserved Y.
        outcomes,_,pairs=hist.enumerate_scores(
            23,edges,groups,tests,(1,1),[],reverse=args.reverse,
            cap=2**17 if args.reverse else 2**18,tick=tick)
        records.extend(ind.summarize(keys,outcomes,fields,pairs,trials,details,groups,edges,table))
        total = int(outcomes[0].sum())
        hits=np.stack([s for k in keys for hit,copy,_ in [fields[k]]
                       for s in [hit,hit & ~copy,~copy]])
        a = c.full(table)
        blocks = [[a[i][:2] for i in group] for group in c.assignment(table)[3]]
        reconcile(keys, hits, blocks, edges, total, fixed, details, rows, args.reverse,tick)
        print("Assignments",table,total,round(tick(),3),flush=True)
    decisions(trials, fixed)
    records.sort(key=lambda r:(bounds_index(r),r["mode"],r["X"],r["Y"]))
    rows.sort(key=lambda r:(bounds_index(r),r["mode"],r["pattern"]))
    io.save(PREFIX+"hist",records,args.write,per=5000)
    io.save(PREFIX+"patterns",rows,args.write,per=4000)
    print("Elapsed",tick())


if __name__=="__main__":
    main()
