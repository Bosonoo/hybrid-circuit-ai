"""Rebuild CALICOR decisions from per-trial rows on a CPU-only checkout."""
import math,sys
from pathlib import Path
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import test_calico_public as prior
from test_propername_public import table

INPUT = ("fit","history","runs","outcomes","answers","visits","retention","stories")
OUTPUT = ("counts","questions","decisions","writing","summary","changes","choice")


def grade(t):
    fits = {prior.key(row):row for row in t["fit"]}
    assert len(fits) == len(t["fit"])
    histories = prior.index(t["history"])
    assert set(fits) == set(histories)
    for (i,a),v in fits.items():
        assert i in (1,2,3) and a in ("full","slow")
        assert v["active"] == 52464160 and v["identical"] == v["resumed"] == 1
        assert 0 < v["changed_early"] <= v["active"] - 4524288 and 0 < v["changed_tail"] <= 4524288
        assert v["heat"] < 86 and v["peak"] <= 13*2**29
        records = histories[i,a]
        assert [z["step"] for z in records] == list(range(1,513))
        for z in records:
            j = z["step"]
            eta = min(1,j/50)*(.00003+.00027*.5*(1+math.cos(math.pi*max(0,(j-50)/462))))
            assert abs(float(z["rate"])-eta) < 1e-12
            assert abs(float(z["lower_rate"])-eta*(1 if a=="full" else .1)) < 1e-12
            assert math.isfinite(float(z["loss"])) and z["old_labels"] > 0
    maps = {name:prior.index(t[name]) for name in INPUT[3:]}
    scores,metrics,plans = {},{},{}
    for row in t["runs"]:
        i,a = h = prior.key(row)
        assert i in (1,2,3) and h not in scores and a in ("parent","plain","full","slow")
        assert row["plan"] == plans.setdefault(i,row["plan"])
        if a in ("full","slow"):
            assert row["writer"] == fits[h]["whole"] and row["source"] == fits[h]["file"]
            assert row["plan"] == fits[h]["plan"]
        data = {k:b[h] for k,b in maps.items()}
        for k,part in data.items():
            assert prior.c.b.digest(part) == row[k]
        tag = dict(seed=i,arm=a)
        frames,writing,out,met = prior.tally(tag,data["outcomes"],prior.answers(data["answers"]),
                                            data["visits"],data["retention"])
        for k,items in frames.items():
            t[k] += items
        t["writing"] += writing
        stories = data["stories"]
        ordered = sorted(stories,key=lambda q:(q["swap"],q["j"]))
        assert [(v["swap"],v["j"]) for v in ordered] == [(j//12,j%12) for j in range(24)]
        both = [v["form"]*v["cause"] for v in ordered]
        assert all(x in (0,1) for x in both)
        out.update({"story_"+k:sum(v[k] for v in ordered)
                    for k in ("words","form","stated","cause","unsolicited","both")})
        out.update(formed_cause=sum(both),matched=sum(x*y for x,y in zip(both[:12],both[12:],strict=True)))
        scores[h] = out
        metrics[h] = dict(**met,stories=both)
        t["summary"].append(dict(**tag,**out))
    assert all(set(v) == set(scores) for v in maps.values())
    for (i,a),now in sorted(scores.items()):
        if a == "parent" or (i,"parent") not in scores:
            continue
        base = scores[i,"parent"]
        for ctl in ("parent","plain","full"):
            if ctl == a or (i,ctl) not in scores or ctl=="full" and a=="plain":
                continue
            for k,x in metrics[i,a].items():
                diff = [j-l for j,l in zip(x,metrics[i,ctl][k],strict=True)]
                t["changes"].append(dict(seed=i,arm=a,control=ctl,metric=k,n=len(x),
                                         repairs=diff.count(1),spoils=diff.count(-1),gain=sum(diff)))
        worst = min(now[k]-base[k] for k in base if k.startswith("earlier_"))
        held = int(worst>=0 and now["everyday"] >= base["everyday"]-3 and now["unwanted"] <= base["unwanted"])
        useful = int(held and now["identity"] and now["action"] and now["allturns"])
        better = -1
        if a in ("full","slow") and (i,"plain") in scores:
            other = scores[i,"plain"]
            better = int(useful and now["named"] >= other["named"]+39 and now["sets"]>=other["sets"]
                         and now["unwanted"]<=other["unwanted"])
        story = int(now["formed_cause"]>=base["formed_cause"]+3 and now["story_unsolicited"]<=base["story_unsolicited"])
        t["choice"].append(dict(seed=i,arm=a,worst=worst,stable=held,useful=useful,
                                preferable=better,story=story,together=int(better==1 and story)))


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    t = defaultdict(list)
    for k in INPUT:
        t[k] = list(table("calicor",k))
    assert t["runs"]
    grade(t)
    for k in OUTPUT:
        assert t[k] == list(table("calicor",k)),k
    print("CALICOR",len(t["fit"]),len(t["runs"]),len(t["choice"]))
