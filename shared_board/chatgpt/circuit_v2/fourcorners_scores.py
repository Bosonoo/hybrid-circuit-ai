"""FOURCORNERS. Exact cell and rectangle extrema by forced-edge tests.

For each rectangle a success forces four edges and a failure can be
witnessed by just two. A second implementation lists every matching.
"""
from itertools import product
from pathlib import Path
import argparse
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fourcorners_cases as c
import fourcorners_train as training
from exception_sources import Audit
import factortable_layout as io

PREFIX = "fourcorners_"
EXTRA = ("lower", "outer")


def control_set():
    out = tuple(k for name in c.principal_masks() for k in (name, name + "_reverse"))
    assert len(out) == len(set(out)) == 22
    return out


core = c.private("rulepatchr_scores")
core.PREFIX = PREFIX
core.c = c
core.training = training
core.control_set = control_set
ticks, raw = core.ticks, core.raw
tests, select_sources = core.tests, core.select_sources


def rect_events(g, corners, hit):
    """corners contains row-major supports (a,b), (a,d), (s,b), (s,d).

    A pair's position is a flattened ordered index into the prediction table.
    Diagonal pairs force the other two. Only keep compatible quadruples.
    For losses we need the union of the bad events, not their sum.
    """
    assert len(corners) == 4
    wins, losses = set(), set()
    if all(any(hit[p] for p,_ in z) for z in corners):
        for x, y in product(corners[0], corners[3]):
            i, first = x
            j, second = y
            if not (hit[i] and hit[j]):
                continue
            a, b = divmod(i, g.k)
            s, d = divmod(j, g.k)
            # Each diagonal may extend separately while their union
            # cannot. Check the joint domain before both sparse lookups.
            forced = first | second
            assert len(forced) == 4
            if any(g.blocks[e] & forced for e in forced):
                continue
            if forced not in g.cache:
                g.cache[forced] = g.complete(forced) is not None
            if not g.cache[forced]:
                continue
            if hit[a*g.k+d] and hit[s*g.k+b]:
                wins.add(forced)
    for choices in corners:
        losses.update(edges for p, edges in choices if not hit[p])
    return wins, losses


def extrema(g, supports, hit):
    """Maximize successful rectangles, then failed rectangles independently.

    Each step counts one rectangle at most once, including when several
    corners witness the same failure. For the minima and maxima check the
    winning assignments on the individual cells without testing a union.
    """
    success, failure = zip(*(rect_events(g, z, hit) for z in supports), strict=True)
    best, top, _ = g.optimum(success)
    lost, bottom, _ = g.optimum(failure)
    worst = len(supports) - lost
    fixed = tuple(int(not options) for options in failure)
    assert sum(fixed) <= worst <= best <= len(supports)
    for expected, edges in ((best,top), (worst,bottom)):
        assert len(edges) == g.n
        n = 0
        for block in supports:
            block_hits = 0
            for corner in block:
                p, = (pos for pos, pair in corner if pair <= edges)
                block_hits += bool(hit[p])
            n += block_hits == 4
        assert n == expected
    return dict(F4=sum(fixed), W4=worst, B4=best, fixed="f"+"".join(map(str, fixed)))


def blocks(g, supports, targets, versions, assignments):
    """Compare actual, denied-copy and potentially eligible cells separately."""
    labels = {p:y for z,y in zip(supports,targets,strict=True) for p,_ in z}
    hits, free = {}, {}
    for p, pair in (j for z in supports for j in z):
        assert p not in hits
        tests0 = list(zip(versions, labels[p], strict=True))
        hits[p] = all(m[p] == y for m,y in tests0)
        free[p] = not any(m[s*(1+g.k)] == y for m,y in tests0 for s in pair)
    clean = {p:v and free[p] for p,v in hits.items()}
    voters = [[supports[j] for j in quads] for quads in assignments]
    for label, rule in zip(("paired","strict","eligible"), (hits,clean,free), strict=True):
        yield label, extrema(g, voters, rule)


def analyze(inits, decisions, tick, reverse=False):
    bins, cases, quads = {}, {}, {}
    ordered = lambda seq: sorted(seq, reverse=reverse)
    for t in ordered(c.TABLES):
        full = c.full(t)
        idx,left,right,groups = c.assignment(t)
        ids = [[idx.index(j) for j in r] for r in groups]
        g = Audit(23, [q[:2] for q in full[300:415]], reverse)
        supports = select_sources(g,[full[j] for j in idx])
        held = select_sources(g,full[415:])
        targets = list(zip(left,right,strict=True))
        for seed,decay,mask in ordered(product(c.STARTS, (0,1), control_set())):
            tick()
            jobs = [(t,seed,a if decay else a+"0") for a in ("left","right")]
            ordinary = [inits[j] for j in jobs]
            both = [decisions[(*j,mask)] for j in jobs]
            def simple(i, z):
                return all(row[i] == target for row,target in zip(ordinary,z,strict=True))
            common = sum(simple(i,(full[i][2],)*2) for i in range(300) if i not in idx)
            x = sum(simple(i,q) for i,q in zip(idx,targets,strict=True))
            y = sum(simple(i,(full[i][2],)*2) for i in range(415,529))
            upper = sum(any(both[0][p]==both[1][p]==v[2] for p,_ in supp)
                        for supp,v in zip(held,full[415:],strict=True))
            counts = {}
            for role,a,assigned in zip(("left","right"),ordinary,(left,right),strict=True):
                counts[role+"_same"] = sum(a[i]==full[i][2] for i in range(300) if i not in idx)
                counts[role+"_x"] = sum(a[i]==q for i,q in zip(idx,assigned,strict=True))
                counts[role+"_y"] = sum(a[i]==full[i][2] for i in range(415,529))
            outcome, per = tests(g,supports,targets,both,reverse)
            meta = dict(table=t, seed=seed, decay=decay, split=mask)
            key = t,seed,decay,mask
            bins[key] = dict(**meta, **counts, common=common, X0=x, Y0=y, upper_y=upper,
                             **outcome)
            for label,q in blocks(g,supports,targets,both,ids):
                quads[key+(label,)]=dict(**meta, mode=label, **q)
            for j, detail, a, b in zip(idx,per,left,right,strict=True):
                i,h,r = full[j]
                cases[key+(j,)] = dict(**meta, cell=j, row=i, col=h, rule=r, left=a,
                                      right=b, **detail)
    assert len(bins)==396 and len(cases)==396*24 and len(quads)==396*3
    return [[d[k] for k in sorted(d)] for d in (bins, cases, quads)]


def comparisons(scores, quads):
    rows = []
    for t, seed in product(c.TABLES, c.STARTS):
        lookup = {(r["decay"],r["split"]):r for r in scores
                  if (r["table"],r["seed"])==(t,seed)}
        assert len(lookup)==44
        for mode, tail in (("paired",""), ("strict","s")):
            z = {(r["decay"],r["split"]):r for r in quads
                 if (r["table"],r["seed"],r["mode"]) == (t,seed,mode)}
            assert z.keys() == lookup.keys()
            key = 1, "physical"
            main = lookup[key]
            practiced = all(r["common"]+r["X0"]==300 for r in lookup.values())
            kept = z[key]
            f = main["F"+tail]
            for full in (0,1):
                ids = [k for k in lookup if k != key and (full or k[1].split("_")[0] not in EXTRA)]
                assert len(ids)==35+full*8
                other = max(lookup[k]["B"+tail] for k in ids)
                alternative = max(z[k]["B4"] for k in ids)
                rows.append(dict(table=t, seed=seed, mode=mode, controls=len(ids),
                    practice=int(practiced), F1=f, W1=main["W"+tail], B1=main["B"+tail],
                    C1=other, D1=f-other, **{k:kept[k] for k in ("F4","W4","B4","fixed")},
                    C4=alternative, D4=kept["F4"]-alternative,
                    met=int(practiced and f>other and kept["W4"]>0)))
    return rows

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reverse",action="store_true")
    parser.add_argument("--write",action="store_true")
    parser.add_argument("--elapsed",type=float,default=0.)
    args=parser.parse_args()
    tick=ticks(args.elapsed,args.write)
    assert not (args.reverse and args.write)
    data, instances, blocks0 = analyze(*raw(), tick, args.reverse)
    rows = comparisons(data,blocks0)
    for label,z in (("bounds",data), ("cases",instances), ("quads",blocks0), ("gates",rows)):
        tick()
        io.save(PREFIX+label,z,args.write,per=3000)
    for r in rows:
        if r["mode"] == "paired" and r["controls"] == 35:
            print(*(r[k] for k in ("table","seed","F1","C1","W4","F4","B4","C4","met")))
    print("Elapsed",tick())


if __name__ == "__main__":
    main()
