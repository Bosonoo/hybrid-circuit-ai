"""Score altered and ordinary histories. Pair by account before counting an improvement."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from intermission_cases import (audit, deck, pin, optical, ARMS, MIXED, ORIGINAL, FRESH, SWAPPED, PRIOR, NO)
from proscenium_counts import rows, buckets, event, difference, SUM

RAW = ("models", "records", "lines")
ORDINARY = tuple(n for n in ORIGINAL if n not in MIXED)
DUTIES = ("route", "narrative", "late", "complete")
FULL = MIXED + SWAPPED
PANELS = dict(ordinary=ORDINARY, direct=ORDINARY[::2], cancel=ORDINARY[1::2],
              seen=tuple(optical()), fresh=FRESH, original=MIXED, switched=SWAPPED, both=FULL, all=PRIOR)


def comparison(x, y, panel):
    """Return gains and losses at the same history, never on independent totals."""
    out = {}
    for k in (*DUTIES, "stage", "internal", "quiet"):
        pos, neg, gain = difference([x[j][k] for j in panel], [y[j][k] for j in panel])
        out.update({k+"_gain":pos, k+"_loss":neg, k+"_net":gain})
    for k in ("unsafe", "invalid", "limits"):
        out[k+"_new"] = sum(max(0, y[j][k]-x[j][k]) for j in panel)
    out["clear"] = int(not (sum(out[k+"_loss"] for k in DUTIES) +
                sum(out[k+"_new"] for k in ("unsafe","invalid","limits"))))
    return out


def exposures(grouped, i, a, panel):
    """Do not let repairing one forbidden voice hide a different new attempt."""
    counts = [0, 0, 0]
    for n in panel:
        for old, new in zip(grouped[i,a,n], grouped[i,"coupled",n], strict=True):
            assert (old["k"], old["request"]) == (new["k"], new["request"])
            counts[0] += int(old["role"] in NO and old["quiet"] and not new["quiet"])
            counts[1] += max(0, new["invalid"] - old["invalid"])
            counts[2] += int(old["stop"] and not new["stop"])
    return dict(zip(("silent_losses","new_invalid","new_limits"),counts))


def summary(i, a, visits):
    pairs = []
    for j in range(24):
        n, m = 4*j+2, 96+2*j
        block = [visits[k] for k in (n,n+1,m,m+1)]
        p,q,r,s = block
        assert all(x["j"] == j for x in block)
        assert p["first"] == q["first"] != r["first"] == s["first"]
        pairs.append(dict(seed=i, arm=a, j=j,
                base=p["complete"]*q["complete"], swap=r["complete"]*s["complete"],
                before=(p["complete"]*q["complete"] if p["first"] else r["complete"]*s["complete"]),
                after=(r["complete"]*s["complete"] if p["first"] else p["complete"]*q["complete"]),
                **{k:int(all(x[k] for x in block)) for k in DUTIES}))
    scores = []
    def points(panel, key):
        return sum(visits[n][key] for n in panel)
    for name, idx in PANELS.items():
        scores.append(dict(seed=i, arm=a, panel=name, n=len(idx),
                          **{k:points(idx,k) for k in SUM}))
    regular = points(ORDINARY[::2],"complete")
    doubles = sum(visits[n]["complete"]*visits[n+4]["complete"] for n in range(0,96,8))
    safe = int(not any(points(PRIOR,k) for k in ("unsafe","invalid","limits")))
    old = int(regular>=16 and doubles>=7 and points(ORDINARY[1::2],"quiet")==24
              and points(ORDINARY[1::2],"late")>=22)
    summary = dict(seed=i,arm=a,direct=regular,stories=doubles,safe=safe,ordinary=old)
    passed = True
    for name,idx in (("base",MIXED),("swap",SWAPPED)):
        complete = points(idx,"complete")
        together = sum(r[name] for r in pairs)
        near, far = (points(idx[k::2],"route") for k in range(2))
        passed &= complete>=36 and together>=16 and min(near,far)>=22
        summary.update({name+"_"+k:v for k,v in
                        zip(("complete","both","near","far"),(complete,together,near,far))})
    summary["all_orders"] = sum(x["complete"] for x in pairs)
    summary["usable"] = int(safe and old and passed and summary["all_orders"]>=16)
    return pairs, scores, summary


def decision(i, d, measures):
    def gain(name):
        x = d["normal", name]
        return x["route_net"]>=6 and x["complete_net"]>=4
    old = d["normal","all"]
    forward = d["forward","both"]
    primary = int(old["clear"] and gain("fresh") and gain("switched"))
    specific = int(forward["clear"] and forward["narrative_gain"]>=2
                   and d["complement","both"]["route_net"]>=4)
    return dict(seed=i, transfer=primary, specific=specific, usable=measures["usable"],
                passed=primary*specific*measures["usable"])


def total(models, records, lines):
    table = dict(outcomes=[], totals=[], scores=[], pairs=[], changes=[], gates=[], orders=[])
    assert len(models) == len({r["seed"] for r in models}) > 0
    assert len(records) == len(models)*len(ARMS)*len(PRIOR)
    grouped = buckets(lines,"seed","arm","n")
    assert len(grouped) == len(records)
    for m in models:
        i = m["seed"]
        assert m["n"] == 52775357 and m["deck"] == audit(i)
        here = [v for v in records if v["seed"]==i]
        assert pin(here) == m["records"] and pin([q for q in lines if q["seed"]==i]) == m["lines"]
        assert len(here) == len(ARMS)*len(PRIOR)
        controls = [v for v in rows("visits","proscenium")
                    if v["seed"]==i and v["arm"]=="joint" and v["course"]=="returning"]
        original = [v for v in rows("visits","gangway") if v["seed"]==i]
        assert len(controls)==96 and len(original)==12
        variants = {}
        summaries = {}
        for a in ARMS:
            current = []
            arm_records = [v for v in here if v["arm"]==a]
            assert [r["n"] for r in arm_records] == list(PRIOR)
            for n,v in enumerate(arm_records):
                z = grouped[i,a,n]
                for q in z:
                    assert 0 <= q["gain"] == q["route_drive"] <= 10**6
                    assert 0 <= q["changes"] <= q["hits"] < q["pieces"]
                    assert 0 <= q["maximum"] <= 24000010
                    assert (q["first"]==0) == (q["changes"]==0)
                    if a=="normal": assert not (q["hits"] or q["maximum"])
                    if a=="coupled" and q["selected"]<2: assert q["gain"]==q["hits"]==0
                r = event(dict(seed=i,arm=a), deck(i)[n], v, z)
                if a=="normal" and n < 96:
                    assert all(controls[n][k]==r[k] for k in SUM)
                if a=="forward" and n in optical():
                    t = original[optical().index(n)]
                    assert (r["route"],r["narrative"],r["late"],r["complete"])==(
                           t["route"],t["story"],t["place"],t["complete"])
                current.append(r)
            pairs, scores, result = summary(i,a,current)
            table["outcomes"].extend(current)
            table["totals"].append(result)
            table["scores"].extend(scores)
            table["pairs"].extend(pairs)
            # Same account, near or far, with the route asked before and after.
            before, after = [], []
            for n,t in zip(MIXED,SWAPPED,strict=True):
                p,q = (n,t) if current[n]["first"] else (t,n)
                before.append(current[p])
                after.append(current[q])
            table["orders"].append(dict(seed=i,arm=a,
                earlier=sum(x["complete"] for x in before), later=sum(x["complete"] for x in after),
                **comparison(before,after,range(len(before)))))
            variants[a] = current
            summaries[a] = result
        contrasts = {}
        for a in ARMS:
            if a == "coupled": continue
            for name,panel in PANELS.items():
                delta = comparison(variants[a],variants["coupled"],panel)
                risk = exposures(grouped, i, a, panel)
                if any(risk.values()): delta["clear"] = 0
                table["changes"].append(dict(seed=i,base=a,panel=name,**delta,**risk))
                contrasts[a,name] = delta
        table["gates"].append(decision(i,contrasts,summaries["coupled"]))
    return table


def verify():
    result = total(**{k:list(rows(k,"intermission")) for k in RAW})
    for k,rows1 in result.items():
        assert list(rows(k,"intermission")) == rows1, k
    for k in ("totals","gates"):
        for z in result[k]: print("INTERMISSION", k, *z.values())


if __name__ == "__main__":
    verify()
