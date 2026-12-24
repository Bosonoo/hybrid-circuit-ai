"""BRAIDR, public paired comparison. Keep the earlier thresholds intact."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_propername_public import table
import braid_totals as b


def changes(t):
    def key(z):return z["seed"],z["arm"]
    prev={key(q):q for q in t["originalruns"]}
    if not prev:return
    now={key(q):q for q in t["runs"]}
    for z,q in prev.items():
        assert now[z]["state"]==q["state"]+1
        assert all(now[z][k]==q[k]for k in ("parent","model","params","bank","head","deck"))
        for f in b.SETS:
            def panel(group):return {(x["j"],x["d"]):x for x in t[group]if key(x)==z and x["form"]==f}
            updated=panel("items")
            old=panel("originalitems")
            assert len(updated)==48 and old.keys()==updated.keys()
            same=sum(x["fingerprint"]==old[j]["fingerprint"]for j,x in updated.items())
            if f!="return":assert same==48
            info=dict(seed=z[0],arm=z[1],form=f,same=same)
            for criterion in ("event","role","tool","signal","action","ended","complete","name","job","hello"):
                before=sum(x[criterion]for x in old.values())
                after=sum(x[criterion]for x in updated.values())
                better=sum(x[criterion]>old[j][criterion]for j,x in updated.items())
                worse=sum(x[criterion]<old[j][criterion]for j,x in updated.items())
                assert after-before==better-worse
                info.update({criterion:after-before,criterion+"_won":better,criterion+"_lost":worse})
            def repeat(rows):
                return sum(v["copied"]for v in rows.values())/max(1,sum(v["lines"]for v in rows.values()))
            info["reuse"]=round((repeat(updated)-repeat(old))*1000000)
            t["changed"].append(info)
        if z[1]=="twice":
            checks={r["form"]:r for r in t["changed"]if key(r)==z}
            panels={r["form"]:r for r in t["panels"]if key(r)==z}
            w=checks["return"]
            assert set(checks)==set(b.SETS)
            limit=min(checks[f][k]for f in ("common","far")for k in ("name","event"))
            stop=min(x["ended"]for x in checks.values())
            transfer=panels["return"]["role"]-panels["transfer"]["role"]
            reuse=max(x["reuse"]for x in checks.values())
            narrow=int(min(w["role"],w["event"],transfer)>=4 and limit>=-1 and stop>=0 and reuse<=30000)
            t["revision"].append(dict(seed=z[0],event=w["event"],role=w["role"],transfer=transfer,
                          loss=limit,stop=stop,reuse=reuse,narrow=narrow))


def audit():
    assert not sys.flags.optimize
    get=lambda k:list(table("braidr",k))
    t=defaultdict(list)
    for name in ("runs","items","old","originalruns","originalold","originalitems"):
        t[name]=get(name)
    if not t["runs"]:
        assert not t["items"]and not t["old"]and not get("decision")
        print("BRAIDR no replay at this cutoff, no trial graded")
        return
    for i in (1,2,3):
        arms=[a for a in b.ARMS if any(v["arm"]==a and v["seed"]==i for v in t["runs"])]
        if not arms:continue
        for a in arms:b.table(t,i,a)
        b.compare(t,i,arms)
    changes(t)
    for name in ("panels","skills","contrast","decision","changed","revision"):
        assert t[name]==get(name),name
    source={(x["seed"],x["arm"],x["form"],x["j"],x["d"]):x for x in table("braid","items")}
    for x in t["originalitems"]:
        assert x==source[x["seed"],x["arm"],x["form"],x["j"],x["d"]]
    print("BRAIDR",len(t["runs"]),t["revision"])


if __name__=="__main__":
    assert sys.argv[1:]==["--public"]
    audit()
