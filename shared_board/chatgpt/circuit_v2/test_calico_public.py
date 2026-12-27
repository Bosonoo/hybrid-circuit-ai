"""CALICO. Recompute colour-binding and retention gates from answer-free rows."""
from pathlib import Path
from collections import defaultdict,Counter
import sys,re
sys.path.insert(0,str(Path(__file__).resolve().parent))
import calico_cases as c
from test_propername_public import table

INPUT=("courses","training","curve","attempts","runs","outcomes","answers","visits","retention")
OUTPUT=("counts","questions","decisions","writing","summary","changes","choice")


def key(r):
    return r["seed"],r["arm"]


def index(rows):
    bins=defaultdict(list)
    for q in rows:bins[key(q)].append(q)
    return bins


def answers(rows):
    b=defaultdict(dict)
    for q in rows:
        k=q["section"],q["variant"],q["case"],q["flip"],q["order"]
        assert q["request"]in (0,1)and q["request"]not in b[k]
        assert q["exact"]<=q["right"]and q["right"]+q["rival"]<=1 and q["exact"]<=q["stop"]
        b[k][q["request"]]=q
    assert len(b)==144 and all(len(u)==2 and u[0]["before"]==u[1]["before"]for u in b.values())
    return b


def describe(tag,branches):
    lines=[]
    for section,variants in (("seen",("all","named","mine","order","write")),("action",("all","plain","cross"))):
        for mode in variants:
            group={k:z for k,z in branches.items()if k[0]==section and(mode=="all"or k[1]==mode)}
            paired=defaultdict(list)
            for k,pair in sorted(group.items()):paired[k[2]].append(all(q["exact"]for q in pair.values()))
            assert all(len(p)==(4 if section=="action"else 1)for p in paired.values())
            if section=="action":assert len(paired)==(24 if mode=="all"else 12)
            if section=="seen"and mode=="all":assert len(paired)==48
            totals={z:sum(q[z]for e in group.values()for q in e.values())for z in ("right","rival","exact","stop","blocked")}
            lines.append(dict(**tag,section=section,variant=mode,n=len(group)*2,**totals,
                    pairs=sum(map(sum,paired.values())),sets=len(paired),full=sum(all(x)for x in paired.values())))
    return lines


def tally(tag,flags,values,visits,held):
    entry=c.sw.tag(tag["seed"],tag["arm"],0 if tag["arm"]=="parent"else c.N)
    frames=c.sw.analyse(flags,entry)
    for row in frames["counts"]:assert row["n"]==96
    writing=describe(tag,values)
    small,big,novel=writing[-3:]
    assert small["full"]==big["full"]+novel["full"]
    assert len(held)==96 and len(visits)==192
    earlier={k:sum(h["exact"]for h in held if h["task"]==k)for k in sorted({r["task"]for r in held})}
    assert set(Counter(q["task"]for q in held).values())=={24}
    status=frames["decisions"][0]
    names=sum(e["names_both"]for e in frames["counts"])
    bycase={(f["case"],f["delay"],f["ask"]):f["result"]for f in flags}
    strict=[int(bycase[j,d,"owner"]==0 and bycase[j,d,"other"]==1)for j in range(192)for d in range(2)]
    assert sum(strict)==names
    events=[int(all(q["exact"]for q in pair.values()))for k,pair in sorted(values.items())if k[0]=="action"]
    assert sum(events)==small["pairs"]
    results=dict(named=names,identity=status["binding"],allturns=status["conversation"],
            practice=writing[0]["pairs"],both=small["pairs"],sets=small["full"],basic=big["full"],
            cross=novel["full"],action=int(small["full"]>=18 and min(big["full"],novel["full"])>=8),
            everyday=sum(r["complete"]for r in visits),unwanted=sum(r["unwanted"]for r in visits),
            spoken=sum(r["exact"]for r in visits),**{"earlier_"+k:v for k,v in earlier.items()})
    metrics=dict(names=strict,action=events,ordinary=[r["complete"]for r in sorted(visits,key=lambda q:q["case"])])
    return frames,writing,results,metrics


def grade(t):
    deck=c.verify()
    assert deck=="26a0a5cfc25139746825b71ff9d4fcc33bd46d881993cc7bc83349fa54e43d61"
    courses={k["seed"]:k for k in t["courses"]}
    assert set(courses)=={1,2,3}
    for i,row in courses.items():
        assert row["deck"]==deck and row["swatch"]==c.b.digest(c.sw.deck())
        assert row["longest"]<=256 and row["unique"]<=5120 and row["skip"]>=0
    train={key(row):row for row in t["training"]}
    curves=index(t["curve"])
    assert set(curves)==set(train)
    for (i,a),q in train.items():
        assert a in c.MODES and q["course"]==courses[i]["plan"]
        assert q["end"]==q["step_count"]==c.N and q["restored"]==10
        assert (q["swaps"]==0)==(a=="plain")and q["identical"]==1
        seq=curves[i,a]
        assert [x["step"]for x in seq]==list(range(1,c.N+1))
        assert sum(v["labels"]for v in seq)==courses[i]["labels"]
        assert sum(v["old_labels"]for v in seq)==courses[i]["rehearsal"]
        for arm in c.MODES:
            if (i,arm) in train:
                for l,r in zip(seq,curves[i,arm],strict=True):
                    assert all(l[z]==r[z]for z in ("step","labels","old_labels","rate","window"))
    maps={f:index(t[f])for f in ("outcomes","answers","visits","retention")}
    checks={}
    diffs={}
    for z in t["runs"]:
        i,a=h=key(z)
        assert h not in checks and a in (*c.MODES,"parent")and z["ticks"]>0
        if a!="parent":assert z["writer"]==train[h]["combined"]and z["source"]==train[h]["trial"]
        assert z["plan"]==courses[i]["plan"]
        data={f:bins[h]for f,bins in maps.items()}
        for name,rows in data.items():assert c.b.digest(rows)==z[name]
        tag=dict(seed=i,arm=a)
        frames,writing,res,met=tally(tag,data["outcomes"],answers(data["answers"]),data["visits"],data["retention"])
        for k,v in frames.items():t[k]+=v
        t["writing"]+=writing
        checks[h]=res
        diffs[h]=met
        t["summary"].append(dict(**tag,**res))
    assert all(set(v)==set(checks)for v in maps.values())
    for (i,a),now in sorted(checks.items()):
        if a=="parent"or (i,"parent")not in checks:continue
        base=checks[i,"parent"]
        for ctrl in ("parent","plain","unused"):
            if ctrl==a or(i,ctrl)not in checks:continue
            for metric,vals in diffs[i,a].items():
                delta=[n-o for n,o in zip(vals,diffs[i,ctrl][metric],strict=True)]
                t["changes"].append(dict(seed=i,arm=a,control=ctrl,metric=metric,n=len(vals),
                        repairs=delta.count(1),spoils=delta.count(-1),gain=sum(delta)))
        worst=min(now[k]-base[k]for k in base if k.startswith("earlier_"))
        stable=int(worst>=0 and now["unwanted"]<=base["unwanted"] and now["everyday"]>=base["everyday"]-3)
        useful=int(stable and now["identity"] and now["action"] and now["allturns"])
        preference=-1
        if a=="rival"and all((i,x)in checks for x in c.MODES):
            preference=int(useful and all(now["named"]-r["named"]>=39 and now["sets"]>=r["sets"] and
                      now["unwanted"]<=r["unwanted"] for r in (checks[i,"plain"],checks[i,"unused"])))
        t["choice"].append(dict(seed=i,arm=a,worst_change=worst,stable=stable,useful=useful,prefer=preference))


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    t=defaultdict(list)
    for field in INPUT:t[field]=list(table("calico",field))
    grade(t)
    for f in OUTPUT:assert t[f]==list(table("calico",f)),f
    print("CALICO",len(t["training"]),len(t["runs"]),t["summary"],t["choice"])
